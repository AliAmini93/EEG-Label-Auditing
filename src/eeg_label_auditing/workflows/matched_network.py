"""Matched-refit audits, networks (GPU recommended): IRL and PERM-F arms for EEGNet-8,2 and ShallowConvNet.

Per Dreyer2023 participant, routes G500, W500, G2000, N2000, seed 1805 + participant, one group of 22 refits x 5 folds
= 110 models per route and network:
  --arms main : refits [LD1, LD2 (the stored draws; parity), IRL1..IRL10, PERM1..PERM10]
  --arms ld10 : contingency: refits [LD1..LD10] (the stored draws), 50 models
Refit 0 and LD refits 1-10 of the analysis come from the refits-network units (layout 0.05:10,0.5:2), whose labels,
folds and q = 0.5 refits are checked against the specification first. The stored LD refits were trained in other
groups (groups of 65 in refits-network) than the matched arms, and floating-point results can depend on the group
shape, the kernels and the run. The LD1-2 parity refits are therefore compared with the stored LD refits before the
stored ones are used (matched-analyse --ld-source). The archived matched arms were trained in groups of 110 for 34
participants and of 55 for the other 49 (after an out-of-memory stop); the group size of every unit is recorded in its
metadata. This workflow never reduces --max-group on its own.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .. import designs as sd
from .. import numerics, runtime, units
from ..data import stores

PIPES = ("G500", "W500", "G2000", "N2000")
NETS = ("EEGNet", "Shallow")
EPOCHS, SCORE_EPOCHS = 100, (25, 50, 100)


def layout(arms: str, y, flip_ld, irl, z_perm) -> tuple[np.ndarray, list[str]]:
    lab = lambda f: np.where(f, 1 - y[None, :], y[None, :])                                   # noqa: E731
    if arms == "main":
        rows = np.concatenate([lab(flip_ld[:2]), lab(irl[:10]), z_perm[:10]])
        names = ["LD1", "LD2"] + [f"IRL{i}" for i in range(1, 11)] + [f"PERM{i}" for i in range(1, 11)]
    else:
        rows = lab(flip_ld[:10])
        names = [f"LD{i}" for i in range(1, 11)]
    return rows.astype(np.int64), names


def add_parser(sub) -> None:
    p = sub.add_parser("matched-network", help="matched-refit audit arms, networks (GPU recommended)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True, help="Dreyer2023 EEG window store (build-store)")
    p.add_argument("--refits", nargs="+", required=True, help="unit directories of refits-network (all four routes)")
    p.add_argument("--out", required=True)
    p.add_argument("--arms", choices=("main", "ld10"), default="main")
    p.add_argument("--nets", default=",".join(NETS))
    p.add_argument("--max-group", type=int, default=110,
                   help="models trained as one block (110 as in the analysis; never reduced automatically)")
    numerics.add_arguments(p)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run)


def _stored(dirs, pid) -> dict:
    merged = {}
    for d in dirs:
        f = units.unit_path(d, pid)
        if f.exists():
            merged.update(units.load(f))
    return merged


def run(a) -> int:
    torch, dev, nrec = numerics.setup(a)
    from .. import networks as deep

    nets = tuple(a.nets.split(","))
    params = {"arms": a.arms, "nets": list(nets), "pipelines": list(PIPES), "epochs": EPOCHS, "max_group": a.max_group,
              "seed": "1805+participant", "numerics": a.numerics}
    layouts = {}
    ids = stores.participants(a.store)[:a.limit or None]
    si, sn = (int(v) for v in a.shard.split("/"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    required = tuple(f"{t}__{n}__pred" for t in PIPES for n in nets)
    todo, kept_other_group = [], 0
    for p in ids[si::sn]:
        f = units.unit_path(out, p)
        if f.exists():
            diff = units.params_diff(units.unit_params(f), params, ignore=("max_group",))
            if diff:                                    # never overwrite units written with other settings
                raise SystemExit(f"error: {f.name} in the output folder was written with other parameters "
                                 f"({', '.join(diff)}); use a new --out")
            if units.complete(f, required):
                kept_other_group += int(units.unit_params(f).get("max_group") != params["max_group"])
                continue
        todo.append(p)
    if kept_other_group:                                # a resumed run with another --max-group (recorded per unit)
        print(f"note: {kept_other_group} completed units with another max_group are kept; new units use {a.max_group} "
              "(the group size is recorded in every unit)", file=sys.stderr)
    clock, per_unit = runtime.Clock(), []
    for pid in todo:
        t1 = time.time()
        y, rec_run, x = stores.load_participant(a.store, pid, kind="eeg", dtype=np.float32)
        x = (x - x.mean(axis=3, keepdims=True)) / (x.std(axis=3, keepdims=True) + 1e-8)      # per-window channel z-score
        irl = sd.irl_flips(y.size, pid, 10)
        z_perm = np.stack([sd.perm_labels(y, rec_run, pid, j) for j in range(1, 11)])
        save = {"y": y.astype(np.int8), "rec_run": rec_run.astype(np.int8), "irl_flip": irl, "perm_z": z_perm.astype(np.int8)}
        z = _stored(a.refits, pid)
        if not (np.array_equal(z["y"], y) and np.array_equal(z["rec_run"], rec_run)):
            raise RuntimeError("stored labels differ from the window metadata")
        flip_ld = z["flip"][np.flatnonzero(np.isclose(z["dose"], 0.05))]
        if not np.array_equal(z["flip"][np.flatnonzero(np.isclose(z["dose"], 0.5))], irl[:2]):
            raise RuntimeError("stored q = 0.5 refits are not the first rows of the IRL stream")
        for tag in PIPES:
            trial, off, fold = sd.folds(tag, y, rec_run, pid)
            if not (np.array_equal(z[f"{tag}__fold"], fold) and np.array_equal(z[f"{tag}__trial"], trial)):
                raise RuntimeError(f"fold/trial mismatch for {tag}")
            labels, names = layout(a.arms, y, flip_ld, irl, z_perm)
            X = torch.as_tensor(x[trial, off], device=dev)
            lay = numerics.group_layout([(int(k), r) for k in np.unique(fold) for r in range(labels.shape[0])], a.max_group)
            layouts.setdefault(tag, {}).setdefault(lay["sha256"], {**lay, "participants": 0})["participants"] += 1
            for name in nets:
                r = deep.run_pipeline_readouts(name, X, fold, labels[:, trial], seed=1805 + pid, device=dev, epochs=EPOCHS,
                                      score_epochs=SCORE_EPOCHS, max_group=a.max_group)
                key = f"{tag}__{name}"
                save[f"{key}__pred"] = r["pred_ep"][-1].astype(np.int8)
                save[f"{key}__score"] = r["score"][-1]
                save[f"{key}__predep"] = np.packbits(r["pred_ep"], axis=-1)
            del X
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        save["ld_flip"] = flip_ld[:10]
        save["run_names"] = np.asarray(json.dumps(names))
        save["__meta__"] = np.asarray(json.dumps({"params": params, "unit_wall_seconds": time.time() - t1}))
        units.atomic_savez(units.unit_path(out, pid), **save)
        per_unit.append(time.time() - t1)
        print(f"shard {a.shard}: unit {len(per_unit)}/{len(todo)} done in {per_unit[-1]:.0f}s", flush=True)
    units.atomic_json(out / f"RUN_RECEIPT_{a.arms}_shard{si}of{sn}_{int(time.time())}.json",
                      {"workflow": "matched-network", "params": params, "units": len(per_unit), "device": str(dev),
                       "torch": torch.__version__, **{**nrec, "group_layouts": layouts}, **clock.read()})
    return 0
