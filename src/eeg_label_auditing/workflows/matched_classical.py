"""Matched-refit audits, classical decoders (CPU): IRL, PERM-F and PERM-RF arms on the Dreyer2023 covariance store.

Per participant, on routes G500, W500, G2000, N2000 (MDM, CSP+LDA, TS+LR, TS+SVM, TS+1NN) and Sin/Sout (TS+LR with
supervised selection): IRL refits 5-20 (independent q = 0.5; refits 1-4 are the q = 0.5 refits of the own-label
refit unit), PERM-F refits 1-20 (within-recording-run label permutations, fixed folds), PERM-RF refits 1-10
(permutations with recomputed folds); TS+MLP on G500/W500: PERM-F 1-4 and PERM-RF 1-4; parity refits (refit 0, LD
refits 1-2, IRL refits 1-4) for the first four participants. Refit 0 and the LD refits are read from the own-label
refit units of `refits-classical` (layout 0.05:20, 0.1:10, 0.5:4), whose labels, folds and stored q = 0.5 refits are
checked against the specification before any fit.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import decoders as dec
from .. import designs as sd
from .. import runtime, units
from ..data import stores

FIXED = ("G500", "W500", "G2000", "N2000")
FIVE = ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN")
N_IRL, N_PERMF, N_PERMRF, N_MLP = 20, 20, 10, 4
PARAMS = {"irl_rows": [5, N_IRL], "permf": N_PERMF, "permrf": N_PERMRF, "mlp_perm": N_MLP, "parity_rows": "run0,LD1-2,IRL1-4"}


def check_design(pid: int, y, rec_run, refit_unit: Path, mlp_unit: Path | None) -> dict:
    """Stored labels, folds and q = 0.5 refits against the specification and the IRL stream."""
    irl = sd.irl_flips(y.size, pid, N_IRL)
    z = units.load(refit_unit)
    if not (np.array_equal(z["y"], y) and np.array_equal(z["rec_run"], rec_run)):
        raise RuntimeError("stored labels differ from the window metadata")
    for tag in FIXED + ("Sin", "Sout"):
        t_s, _, f_s = sd.folds(tag, y, rec_run, pid)
        if not (np.array_equal(f_s, z[f"{tag}__fold"]) and np.array_equal(t_s, z[f"{tag}__trial"])):
            raise RuntimeError(f"fold/trial mismatch for {tag}")
    if not np.array_equal(z["flip"][np.flatnonzero(np.isclose(z["dose"], 0.5))], irl[:4]):
        raise RuntimeError("stored q = 0.5 refits are not the first rows of the IRL stream")
    if mlp_unit is not None:
        zm = units.load(mlp_unit)
        if not np.array_equal(zm["flip"][np.isclose(zm["dose"], 0.5)], irl[:4]):
            raise RuntimeError("stored q = 0.5 refits (TS+MLP) are not the first rows of the IRL stream")
    ld = z["flip"][np.flatnonzero(np.isclose(z["dose"], 0.05))][:2]
    return {"irl": irl, "ld12": ld}


def fit_fixed(covs, y, rec_run, pid, labels_t: np.ndarray, decoders, tags) -> dict:
    out = {}
    for tag in tags:
        trial, off, fold = sd.folds(tag, y, rec_run, pid)
        res = dec.run_pipeline(covs[trial, off], fold, labels_t[:, trial], decoders)
        for d, (pred, score) in res.items():
            if (pred < 0).any() or not np.isfinite(score).all():
                raise FloatingPointError(f"{tag}/{d}: unscored or non-finite output")
            out[tag, d] = (pred, score)
    return out


def fit_selection(covs, y, rec_run, pid, labels_t, fold_override=None) -> dict:
    trial, off, fold = sd.folds("G500", y, rec_run, pid)
    if fold_override is not None:
        fold = fold_override
    res = dec.run_selection(covs[trial, off], fold, labels_t[:, trial], sd.SELECT_K)
    return {(tag, "TSLR"): v for tag, v in res.items()}


def fit_permrf(covs, y, rec_run, pid, z_runs: np.ndarray, decoders, tags, selection: bool) -> tuple[dict, dict]:
    preds, folds = {}, {}
    for j in range(z_runs.shape[0]):
        z = z_runs[j]
        for tag in tags:
            trial, off, fold = sd.perm_rf_folds(tag, z, rec_run, pid, j + 1)
            folds.setdefault(tag, []).append(fold.astype(np.int8))
            res = dec.run_pipeline(covs[trial, off], fold, z[None, trial], decoders)
            for d, (pred, score) in res.items():
                preds.setdefault((tag, d), []).append((pred[0], score[0]))
        if selection:
            trial, off, fold = sd.perm_rf_folds("Sin", z, rec_run, pid, j + 1)
            folds.setdefault("Sin", []).append(fold.astype(np.int8))
            for key, (pred, score) in fit_selection(covs, y, rec_run, pid, z[None, :], fold_override=fold).items():
                preds.setdefault(key, []).append((pred[0], score[0]))
    out = {k: (np.stack([p for p, _ in v]), np.stack([s for _, s in v])) for k, v in preds.items()}
    return out, {k: np.stack(v) for k, v in folds.items()}


def participant(pid: int, store: str, refit_dir: str, mlp_dir: str | None, parity: bool) -> dict:
    warnings.filterwarnings("ignore")
    clock = runtime.Clock()
    y, rec_run, covs = stores.load_participant(store, pid)
    des = check_design(pid, y, rec_run, units.unit_path(refit_dir, pid), units.unit_path(mlp_dir, pid) if mlp_dir else None)
    irl, ld12 = des["irl"], des["ld12"]
    z_perm = np.stack([sd.perm_labels(y, rec_run, pid, j) for j in range(1, N_PERMF + 1)])
    save = {"y": y.astype(np.int8), "rec_run": rec_run.astype(np.int8), "irl_flip": irl[4:N_IRL], "perm_z": z_perm.astype(np.int8)}
    timing = {}
    t = time.process_time()
    lab_irl = np.where(irl[4:N_IRL], 1 - y[None, :], y[None, :])
    fixed_labels = np.concatenate([lab_irl, z_perm])                       # 16 IRL + 20 PERM-F refits
    res = fit_fixed(covs, y, rec_run, pid, fixed_labels, FIVE, FIXED)
    res.update(fit_selection(covs, y, rec_run, pid, fixed_labels))
    for (tag, d), (pred, score) in res.items():
        save[f"irl__{tag}__{d}__pred"], save[f"irl__{tag}__{d}__score"] = pred[:16], score[:16]
        save[f"permf__{tag}__{d}__pred"], save[f"permf__{tag}__{d}__score"] = pred[16:], score[16:]
    timing["fixed_folds_36_runs_cpu_s"] = time.process_time() - t
    t = time.process_time()
    rf, rf_folds = fit_permrf(covs, y, rec_run, pid, z_perm[:N_PERMRF], FIVE, FIXED, True)
    for (tag, d), (pred, score) in rf.items():
        save[f"permrf__{tag}__{d}__pred"], save[f"permrf__{tag}__{d}__score"] = pred, score
    for tag, f in rf_folds.items():
        save[f"permrf_fold__{tag}"] = f
    timing["permrf_10_runs_cpu_s"] = time.process_time() - t
    if mlp_dir:
        t = time.process_time()
        mlp = fit_fixed(covs, y, rec_run, pid, z_perm[:N_MLP], ("TSMLP",), ("G500", "W500"))
        for (tag, d), (pred, score) in mlp.items():
            save[f"permf__{tag}__{d}__pred"], save[f"permf__{tag}__{d}__score"] = pred, score
        mrf, _ = fit_permrf(covs, y, rec_run, pid, z_perm[:N_MLP], ("TSMLP",), ("G500", "W500"), False)
        for (tag, d), (pred, score) in mrf.items():
            save[f"permrf__{tag}__{d}__pred"], save[f"permrf__{tag}__{d}__score"] = pred, score
        timing["mlp_8_runs_cpu_s"] = time.process_time() - t
    if parity:
        t = time.process_time()
        par = np.concatenate([y[None, :], np.where(ld12, 1 - y[None, :], y[None, :]), np.where(irl[:4], 1 - y[None, :], y[None, :])])
        res = fit_fixed(covs, y, rec_run, pid, par, FIVE, FIXED)
        res.update(fit_selection(covs, y, rec_run, pid, par))
        if mlp_dir:
            res.update(fit_fixed(covs, y, rec_run, pid, par, ("TSMLP",), ("G500", "W500")))
        for (tag, d), (pred, score) in res.items():
            save[f"parity__{tag}__{d}__pred"], save[f"parity__{tag}__{d}__score"] = pred, score
        timing["parity_7_runs_cpu_s"] = time.process_time() - t
    save["__meta__"] = np.asarray(json.dumps({"params": PARAMS, "timing": timing, "parity": bool(parity), **clock.read()}))
    return save


def _job(a):
    pid, store, refit_dir, mlp_dir, out_dir, parity = a
    runtime.be_nice()
    units.atomic_savez(units.unit_path(out_dir, pid), **participant(pid, store, refit_dir, mlp_dir, parity))
    return pid


def add_parser(sub) -> None:
    p = sub.add_parser("matched-classical", help="matched-refit audit arms, classical decoders (CPU)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True, help="Dreyer2023 window store (build-store)")
    p.add_argument("--refits", required=True, help="unit directory of refits-classical (layout 0.05:20,0.1:10,0.5:4)")
    p.add_argument("--refits-mlp", default=None, help="unit directory of refits-classical --decoders TSMLP (optional)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run)


def run(a) -> int:
    ids = stores.participants(a.store)
    parity_ids = set(ids[:4])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in (ids[:a.limit] if a.limit else ids)
            if not units.complete(units.unit_path(out, p), ("perm_z", "irl_flip", "permf__Sout__TSLR__pred"), PARAMS)]
    jobs = [(p, a.store, a.refits, a.refits_mlp, str(out), p in parity_ids) for p in todo]
    clock = runtime.Clock()
    with Pool(min(a.workers, max(1, len(jobs))), initializer=runtime.be_nice) as pool:
        for i, pid in enumerate(pool.imap_unordered(_job, jobs), 1):
            print(f"unit {i}/{len(jobs)} done", flush=True)
    units.atomic_json(out / f"RUN_RECEIPT_{int(time.time())}.json", {"workflow": "matched-classical", "units": len(jobs),
                                                                       "params": PARAMS, **clock.read()})
    return 0
