"""Own-label refits for the recovery analyses: classical decoders (CPU) and convolutional networks (GPU).

refits-classical  covariance windows of Lee2019 or Dreyer2023; refit 0 unmodified, then independent Bernoulli flips of
                  whole trials (designs.label_runs, bernoulli_v2: doses 0.02 x 50, 0.05 x 20, 0.1 x 10, 0.2 x 10,
                  0.5 x 4; --refits keeps the first k refits of chosen doses); routes G500/W500, G1000/W1000,
                  G2000/N2000; Sin/Sout (TS+LR with supervised feature selection inside / outside the folds).
refits-lowdose    the same pipelines at a low dose (F1: 0.0125 x 80, G500/W500), with exact-count flips per class (F3:
                  0.05 x 20 and 0.5 x 4, G500), or independent against exact-count flips on G2000/N2000 (F4, the
                  cancellation check; analysed by `cancellation`), four decoders.
refits-network    EEG windows; grouped EEGNet-8,2 and ShallowConvNet (Adam 1e-3, batch 64, 100 epochs, final epoch,
                  seed 1805 + participant [+ offset]); final-epoch predictions and per-epoch predictions (bit-packed).
Predictions are scored later against the TRUE label (scoring.unit_scores).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import decoders as dec
from .. import designs as ds
from .. import numerics, runtime, units
from ..data import stores

PIPELINES = ("G500", "W500", "G1000", "W1000", "G2000", "N2000")
LOWDOSE = {"F1": {"pipelines": ("G500", "W500"), "decoders": ("TSLR", "TSSVM", "MDM", "CSPLDA"), "flips": "f1"},
           "F3": {"pipelines": ("G500",), "decoders": ("TSLR", "TSSVM", "MDM", "CSPLDA"), "flips": "f3"},
           "F4": {"pipelines": ("G2000", "N2000"), "decoders": ("TSLR", "TSSVM", "MDM", "CSPLDA"), "flips": "f4"}}


def stage_ids(cohort: str, stage: str, ids: list[int]) -> list[int]:
    """Lee2019: development participants (identifier mod 4 == 1) for the pilot, the others for the confirmatory
    analysis, all 54 for the network and low-dose analyses. Dreyer2023: all eligible participants."""
    if cohort != "lee2019" or stage == "all":
        return ids
    return [i for i in ids if (i % 4 == 1) == (stage == "pilot")]


def classical_participant(pid, store, decoders, pipelines, with_selection, scheme, refits) -> dict:
    runtime.quiet_known_warnings()
    y, rec_run, covs = stores.load_participant(store, pid)
    lr = ds.label_runs(y, rec_run, pid, scheme)
    if refits:
        keep = ds.select_refits(lr, refits)
        lr = {"flip": lr["flip"][keep], "dose": lr["dose"][keep]}
    labels = ds.assigned_labels(y, lr["flip"])
    save = {"y": y.astype(np.int8), "rec_run": rec_run.astype(np.int8), "flip": lr["flip"], "dose": lr["dose"]}
    for tag in pipelines:
        trial, off, fold = ds.folds(tag, y, rec_run, pid)
        save[f"{tag}__trial"], save[f"{tag}__fold"] = trial.astype(np.int16), fold.astype(np.int8)
        for d, (pred, score) in dec.run_pipeline(covs[trial, off], fold, labels[:, trial], decoders).items():
            if (pred < 0).any() or not np.isfinite(score).all():
                raise FloatingPointError(f"{tag}/{d}: unscored or non-finite output")
            save[f"{tag}__{d}__pred"], save[f"{tag}__{d}__score"] = pred, score
    if with_selection:
        trial, off, fold = ds.folds("G500", y, rec_run, pid)
        for tag, (pred, score) in dec.run_selection(covs[trial, off], fold, labels[:, trial], ds.SELECT_K).items():
            save[f"{tag}__trial"], save[f"{tag}__fold"] = trial.astype(np.int16), fold.astype(np.int8)
            save[f"{tag}__TSLR__pred"], save[f"{tag}__TSLR__score"] = pred, score
    return save


def lowdose_participant(pid, store, module) -> dict:
    runtime.quiet_known_warnings()
    cfg = LOWDOSE[module]
    y, rec_run, covs = stores.load_participant(store, pid)
    mode = None
    if cfg["flips"] == "f4":
        flip, dose, mode = ds.f4_flips(y, pid)
    else:
        flip, dose = ds.f1_flips(y.size, pid) if cfg["flips"] == "f1" else ds.f3_flips(y, pid)
    labels = ds.assigned_labels(y, flip)
    save = {"y": y.astype(np.int8), "rec_run": rec_run.astype(np.int8), "flip": flip, "dose": dose}
    if mode is not None:
        save["flip_mode"] = mode
    for tag in cfg["pipelines"]:
        trial, off, fold = ds.folds(tag, y, rec_run, pid)
        save[f"{tag}__trial"], save[f"{tag}__fold"] = trial.astype(np.int16), fold.astype(np.int8)
        for d, (pred, score) in dec.run_pipeline(covs[trial, off], fold, labels[:, trial], cfg["decoders"]).items():
            if (pred < 0).any() or not np.isfinite(score).all():
                raise FloatingPointError(f"{tag}/{d}: unscored or non-finite output")
            save[f"{tag}__{d}__pred"], save[f"{tag}__{d}__score"] = pred, score
    return save


def _job(a):
    kind, pid, out_dir, kw = a
    t0 = time.time()
    save = classical_participant(pid, **kw) if kind == "classical" else lowdose_participant(pid, **kw)
    units.atomic_savez(units.unit_path(out_dir, pid), **save)
    return pid, time.time() - t0


def _check_refits(scheme: str, spec: str) -> None:
    """Fail before any fitting if a --refits item asks for a dose or a count the scheme does not have."""
    if not spec:
        return
    have = dict(ds.SCHEMES[scheme])
    for item in spec.split(","):
        try:
            q, k = item.split(":")
            q, k = float(q), int(k)
        except ValueError:
            raise SystemExit(f"error: --refits item {item!r} is not dose:count") from None
        n = next((v for d, v in have.items() if abs(d - q) < 1e-9), 0)
        if k > n:
            raise SystemExit(f"error: --refits asks for {k} refits at dose {q}, scheme {scheme} has {n} "
                             f"(doses: {', '.join(f'{d}:{v}' for d, v in have.items())}; use --refits \"\" for the whole scheme)")


def _pool(kind, ids, out_dir, kw, workers, params):
    out = Path(out_dir)
    units.lock_params(out, params)
    todo = [p for p in ids if not units.unit_path(out, p).exists()]
    clock = runtime.Clock()
    with Pool(min(workers, max(1, len(todo))), initializer=runtime.be_nice) as pool:
        for i, (_, sec) in enumerate(pool.imap_unordered(_job, [(kind, p, str(out), kw) for p in todo]), 1):
            print(f"unit {i}/{len(todo)} done in {sec:.0f}s", flush=True)
    return {"units": len(todo), **clock.read()}


def run_classical(a) -> int:
    ids = stage_ids(a.cohort, a.stage, stores.participants(a.store))[:a.limit or None]
    _check_refits(a.scheme, a.refits)
    kw = {"store": a.store, "decoders": tuple(a.decoders.split(",")), "pipelines": tuple(a.pipelines.split(",")),
          "with_selection": not a.no_selection, "scheme": a.scheme, "refits": a.refits}
    params = {"workflow": "refits-classical", "cohort": a.cohort, "stage": a.stage, **{k: v for k, v in kw.items() if k != "store"}}
    rec = _pool("classical", ids, a.out, kw, a.workers, params)
    units.atomic_json(Path(a.out) / "RUN_RECEIPT.json", {"workflow": "refits-classical", "cohort": a.cohort, "stage": a.stage,
                                                         **{k: v for k, v in kw.items() if k != "store"}, **rec})
    return 0


def run_lowdose(a) -> int:
    ids = stage_ids(a.cohort, "all", stores.participants(a.store))[:a.limit or None]
    params = {"workflow": "refits-lowdose", "cohort": a.cohort, "module": a.module}
    rec = _pool("lowdose", ids, a.out, {"store": a.store, "module": a.module}, a.workers, params)
    units.atomic_json(Path(a.out) / "RUN_RECEIPT.json", {**params, **rec})
    return 0


def run_network(a) -> int:
    torch, dev, nrec = numerics.setup(a)
    from .. import networks as deep

    score_epochs = tuple(int(e) for e in a.score_epochs.split(","))
    if score_epochs[-1] != a.epochs:
        raise SystemExit("the last score epoch must be the final epoch")
    _check_refits("bernoulli_v2", a.refits)
    ids = stage_ids(a.cohort, a.stage, stores.participants(a.store))[:a.limit or None]
    si, sn = (int(v) for v in a.shard.split("/"))
    out = Path(a.out)
    units.lock_params(out, {"workflow": "refits-network", "cohort": a.cohort, "stage": a.stage, "models": a.models,
                            "pipelines": a.pipelines, "refits": a.refits, "epochs": a.epochs, "score_epochs": a.score_epochs,
                            "seed_offset": a.seed_offset, "max_group": a.max_group, "trainer": a.trainer,
                            "numerics": a.numerics})
    todo = [p for p in ids[si::sn] if not units.unit_path(out, p).exists()]
    clock, per_unit, layouts = runtime.Clock(), [], {}
    for pid in todo:
        t1 = time.time()
        y, rec_run, x = stores.load_participant(a.store, pid, kind="eeg", dtype=np.float32)
        x = (x - x.mean(axis=3, keepdims=True)) / (x.std(axis=3, keepdims=True) + 1e-8)  # per-window channel z-score
        lr = ds.label_runs(y, rec_run, pid, "bernoulli_v2")
        keep = ds.select_refits(lr, a.refits)
        flip, dose = lr["flip"][keep], lr["dose"][keep]
        labels = ds.assigned_labels(y, flip)
        save = {"y": y.astype(np.int8), "rec_run": rec_run.astype(np.int8), "flip": flip, "dose": dose,
                "score_epochs": np.asarray(score_epochs, dtype=np.int16)}
        for tag in a.pipelines.split(","):
            trial, off, fold = ds.folds(tag, y, rec_run, pid)
            X = torch.as_tensor(x[trial, off], device=dev)
            save[f"{tag}__trial"], save[f"{tag}__fold"] = trial.astype(np.int16), fold.astype(np.int8)
            lay = numerics.group_layout([(int(k), r) for k in np.unique(fold) for r in range(labels.shape[0])], a.max_group)
            layouts.setdefault(tag, {}).setdefault(lay["sha256"], {**lay, "participants": 0})["participants"] += 1
            for name in a.models.split(","):
                key = f"{tag}__{name}"
                if a.trainer == "final":                  # first network analysis: final-epoch output only
                    pred, score = deep.run_pipeline(name, X, fold, labels[:, trial], seed=1805 + pid + a.seed_offset,
                                                    device=dev, epochs=a.epochs, max_group=a.max_group)
                    save[f"{key}__pred"], save[f"{key}__score"] = pred, score
                    continue
                r = deep.run_pipeline_readouts(name, X, fold, labels[:, trial], seed=1805 + pid + a.seed_offset, device=dev,
                                               epochs=a.epochs, score_epochs=score_epochs, max_group=a.max_group)
                save[f"{key}__pred"] = r["pred_ep"][-1].astype(np.int8)
                save[f"{key}__score"] = r["score"][-1]
                for j, e in enumerate(score_epochs[:-1]):
                    save[f"{key}__score_e{e}"] = r["score"][j].astype(np.float16)
                save[f"{key}__predep"] = np.packbits(r["pred_ep"], axis=-1)
                save[f"{key}__fitfinal"] = np.packbits(r["fit_final"], axis=-1)
            del X
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        units.atomic_savez(units.unit_path(out, pid), **save)
        per_unit.append(time.time() - t1)
        print(f"shard {a.shard}: unit {len(per_unit)}/{len(todo)} done in {per_unit[-1]:.0f}s", flush=True)
    units.atomic_json(out / f"RUN_RECEIPT_shard{si}of{sn}.json", {
        "workflow": "refits-network", "cohort": a.cohort, "stage": a.stage, "units": len(per_unit), "models": a.models,
        "pipelines": a.pipelines, "refits": a.refits, "epochs": a.epochs, "score_epochs": a.score_epochs,
        "seed_offset": a.seed_offset, "max_group": a.max_group, "trainer": a.trainer, "device": str(dev), "torch": torch.__version__,
        **{**nrec, "group_layouts": layouts}, **clock.read()})
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("refits-classical", help="own-label refits, classical decoders (CPU)", description=__doc__, formatter_class=fmt)
    p.add_argument("--store", required=True, help="covariance window store (build-store)")
    p.add_argument("--cohort", choices=("lee2019", "dreyer2023"), required=True)
    p.add_argument("--stage", choices=("confirmatory", "pilot", "all"), default="confirmatory")
    p.add_argument("--out", required=True)
    p.add_argument("--decoders", default=",".join(dec.DECODERS), help="comma list; TSMLP is optional")
    p.add_argument("--pipelines", default=",".join(PIPELINES))
    p.add_argument("--no-selection", action="store_true", help="skip the Sin/Sout routes")
    p.add_argument("--scheme", choices=tuple(ds.SCHEMES), default="bernoulli_v2")
    p.add_argument("--refits", default="0.05:20,0.1:10,0.5:4", help='refit subset, e.g. "0.05:20,0.5:4"; "" = whole scheme (needed with --scheme partition_v1)')
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run_classical)
    p = sub.add_parser("refits-lowdose", help="low-dose (F1), exact-count (F3) or cancellation-check (F4) own-label refits (CPU)", description=__doc__, formatter_class=fmt)
    p.add_argument("--store", required=True)
    p.add_argument("--cohort", choices=("lee2019", "dreyer2023"), required=True, help="recorded in RUN_PARAMS.json; all participants of the store are used")
    p.add_argument("--module", choices=tuple(LOWDOSE), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run_lowdose)
    p = sub.add_parser("refits-network", help="own-label refits, EEGNet-8,2 / ShallowConvNet (GPU recommended)", description=__doc__, formatter_class=fmt)
    p.add_argument("--store", required=True, help="EEG window store (build-store)")
    p.add_argument("--cohort", choices=("lee2019", "dreyer2023"), required=True)
    p.add_argument("--stage", choices=("confirmatory", "pilot", "all"), default="all")
    p.add_argument("--out", required=True)
    p.add_argument("--models", default="EEGNet,Shallow")
    p.add_argument("--pipelines", default="G500,W500")
    p.add_argument("--refits", default="0.05:10,0.5:2")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--score-epochs", default="25,50,100")
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--max-group", type=int, default=80, help="models trained as one block; floating-point results may differ numerically between groupings (never reduced automatically)")
    p.add_argument("--trainer", choices=("readouts", "final"), default="readouts",
                   help="readouts: per-epoch predictions and scores (all network analyses but one); final: final-epoch "
                        "output only, the trainer of the first Lee2019 network refits (seed 0, G500/W500)")
    numerics.add_arguments(p)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run_network)
