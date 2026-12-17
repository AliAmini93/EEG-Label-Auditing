"""DEAP reference-dependence workflows: decomposition and leave-one-trial-out (LOTO) reference (exploratory).

Commands:
  deap-decompose-run      train one decomposition arm (`x1`, `x2`, `a03s`, `fs`, `par`) on DEAP valence segments.
  deap-decompose-analyse  compute cohort decomposition contrasts (D1, D2, D3, R, F4, Holm over R/D1/D2, declared
                          reading) from saved unit directories (reads ref, a03, f, x1, x2, a03s, fs).
  deap-loto-run           train the leave-one-trial-out reference (48 * n_c rows per class, 1920 rows total).
  deap-loto-analyse       compute cohort LOTO contrasts (Y - ref, Y - X1, Y - X2, declared reading) from saved units.

Notes:
  * Historical network units were trained on GPU without determinism flags under the DEAP end-user licence agreement.
    Re-running `deap-decompose-run` or `deap-loto-run` reproduces the protocol (with explicit `--numerics` and
    `--device`), not necessarily bit-identical legacy predictions.
  * The analysis commands read participant-level units and write cohort-level aggregates only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

from .. import numerics, runtime, segment, units
from ..data import deap

NETS = ("EEGNet", "Shallow")
MARGIN = 0.020
RUNS = 24
SEED0 = 1805
LOTO_STREAM = 2020
LOTO_PAD_TAG = 31
LOTO_N_TR = 1920
LOTO_PER_TRIAL = 48
STRAT_STREAM = 1959
FOLDSTRAT_STREAM = 1967
THIN_Q = 0.25

# arm -> (draws_kind, fold_system, design, seed_offset, padding_tag)
ARMS = {
    "x1": ("a03", "DW", "lto", 0, 21),
    "x2": ("f", "DG", "lto", 0, 22),
    "a03s": ("a03", "DW", "cv", 1000, 11),
    "fs": ("f", "DG", "cv", 1000, 15),
    "par": ("a03", "DW", "cv", 0, 11),
}


def t_summary(x) -> dict:
    """Mean, 95 % two-sided t interval, one-sided p-values, se, t, n, n_positive."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_greater": float("nan"), "p_less": float("nan")}
    m = float(arr.mean())
    if n < 2:
        return {"n": n, "mean": m, "lo": float("nan"), "hi": float("nan"), "p_greater": float("nan"), "p_less": float("nan")}
    se = float(arr.std(ddof=1) / np.sqrt(n))
    q = float(sp_stats.t.ppf(0.975, n - 1))
    if se == 0.0:
        pg = 0.0 if m > 0 else (1.0 if m < 0 else 0.5)
        return {"n": n, "mean": m, "lo": m, "hi": m, "p_greater": pg, "p_less": 1.0 - pg, "n_positive": int((arr > 0).sum())}
    tval = m / se
    return {"n": n, "mean": m, "lo": m - q * se, "hi": m + q * se, "se": se, "t": tval,
            "p_greater": float(sp_stats.t.sf(tval, n - 1)), "p_less": float(sp_stats.t.cdf(tval, n - 1)),
            "n_positive": int((arr > 0).sum())}


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    rec = [float(np.mean(pred[y == c] == c)) for c in np.unique(y)]
    return float(np.mean(rec))


def _inside(s: dict, margin: float) -> bool:
    return bool(s["lo"] >= -margin and s["hi"] <= margin)


def _holm(p: dict) -> dict:
    keys = sorted(p, key=lambda k: p[k])
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def stratified_thin_draws(y: np.ndarray, trial: np.ndarray, pid: int, runs: int = RUNS, n_seg: int = deap.N_SEG) -> dict:
    """Class-stratified exact-count thinning draws (round(q * N_c) trials per class, 1 segment kept)."""
    rng = np.random.default_rng([STRAT_STREAM, int(pid)])
    thin = np.zeros((runs + 1, y.size), dtype=bool)
    keep = np.ones((runs + 1, trial.size), dtype=bool)
    order = np.arange(trial.size).reshape(y.size, n_seg)
    for r in range(1, runs + 1):
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            thin[r, rng.choice(idx, size=max(1, int(round(THIN_Q * idx.size))), replace=False)] = True
        for u in np.flatnonzero(thin[r]):
            keep[r, order[u]] = False
            keep[r, rng.choice(order[u])] = True
    return {"thin": thin, "flip": np.zeros_like(thin), "keep": keep}


def fold_allocation(y: np.ndarray, fold_t: np.ndarray, rng: np.random.Generator) -> dict[tuple[int, int], int]:
    """Largest-remainder per-(fold, class) thinned-trial count, ties broken by rng."""
    out: dict[tuple[int, int], int] = {}
    folds = np.unique(fold_t)
    for c in np.unique(y):
        n_c = max(1, int(round(THIN_Q * int(np.sum(y == c)))))
        size = np.array([np.sum((y == c) & (fold_t == k)) for k in folds])
        quota = n_c * size / size.sum()
        base = np.floor(quota).astype(int)
        prio = rng.random(folds.size)
        order = sorted(range(folds.size), key=lambda i: (-(quota[i] - base[i]), prio[i]))
        for i in order[: n_c - int(base.sum())]:
            base[i] += 1
        if (base > size).any() or base.sum() != n_c:
            raise ValueError("allocation exceeds a fold or misses the class total")
        out.update({(int(k), int(c)): int(b) for k, b in zip(folds, base)})
    return out


def foldstrat_thin_draws(y: np.ndarray, trial: np.ndarray, fold_row: np.ndarray, pid: int,
                         runs: int = RUNS, n_seg: int = deap.N_SEG) -> dict:
    """Fold-and-class-stratified exact-count thinning draws for DG (fixed thinned count per fold and class)."""
    rng = np.random.default_rng([FOLDSTRAT_STREAM, int(pid)])
    order = np.arange(trial.size).reshape(y.size, n_seg)
    fold_t = fold_row[order[:, 0]]
    alloc = fold_allocation(y, fold_t, rng)
    thin = np.zeros((runs + 1, y.size), dtype=bool)
    keep = np.ones((runs + 1, trial.size), dtype=bool)
    for r in range(1, runs + 1):
        for (k, c), t in alloc.items():
            if t:
                thin[r, rng.choice(np.flatnonzero((y == c) & (fold_t == k)), size=t, replace=False)] = True
        for u in np.flatnonzero(thin[r]):
            keep[r, order[u]] = False
            keep[r, rng.choice(order[u])] = True
    return {"thin": thin, "flip": np.zeros_like(thin), "keep": keep}


def unpack_masks(u: dict, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    unit = u[f"{prefix}unit"].astype(np.int64)
    keep = np.unpackbits(u[f"{prefix}keep"], axis=-1, count=unit.size).astype(bool)
    return u[f"{prefix}y"].astype(np.int64), unit, u[f"{prefix}thin"].astype(bool), keep


def thinned_predictions(pred: np.ndarray, y: np.ndarray, unit: np.ndarray, thin: np.ndarray, keep: np.ndarray):
    t = thin[1:][:, unit] & keep[1:]
    if not np.all((pred[1:] >= 0)[t]):
        raise ValueError("a thinned kept row is unscored")
    return pred[1:][t], np.broadcast_to(y[unit], t.shape)[t], t


def decompose_jobs(design: str, fold: np.ndarray, d: dict, trial: np.ndarray, runs: int = RUNS):
    """Build (jobs, train_rows, test_rows, n_pad) for one decomposition arm."""
    keep, thin_row = d["keep"], d["thin"][:, trial]
    ks = [int(k) for k in np.unique(fold)]
    tr, te, jobs = {}, {}, []
    if design == "cv":
        for k in ks:
            for r in range(runs + 1):
                jobs.append((k, r))
                tr[len(jobs) - 1] = np.flatnonzero((fold != k) & keep[r])
                te[len(jobs) - 1] = np.flatnonzero((fold == k) & keep[r])
        return jobs, tr, te, max(v.size for v in tr.values())
    n_pad = max(np.flatnonzero((fold != k) & keep[r]).size for k in ks for r in range(runs + 1))
    for k in ks:
        for r in range(1, runs + 1):
            test = np.flatnonzero(keep[r] & thin_row[r] & (fold == k))
            if test.size == 0:
                continue
            jobs.append((k, r))
            tr[len(jobs) - 1] = np.flatnonzero(keep[r] & (~thin_row[r] | (fold != k)))
            te[len(jobs) - 1] = test
    if jobs and max(v.size for v in tr.values()) > n_pad:
        raise ValueError("a leave-thinned-out training set exceeds the paired stage padding length")
    return jobs, tr, te, n_pad


def loto_jobs(y: np.ndarray, trial: np.ndarray, pid: int, per_trial: int = LOTO_PER_TRIAL):
    """One job per held-out trial with per_trial * n_c training segments per class."""
    y_row = y[trial]
    n_c = np.bincount(y, minlength=2)
    n_tr_target = per_trial * int(y.size)
    jobs, tr, te = [], {}, {}
    for t in range(y.size):
        rng = np.random.default_rng([LOTO_STREAM, int(pid), int(t)])
        parts = []
        for c in (0, 1):
            pool = np.flatnonzero((y_row == c) & (trial != t))
            need = per_trial * int(n_c[c])
            if pool.size < need:
                raise ValueError(f"class {c} pool ({pool.size}) smaller than required {need} rows")
            parts.append(rng.choice(pool, size=need, replace=False))
        rows = np.sort(np.concatenate(parts))
        test = np.flatnonzero(trial == t)
        if rows.size != n_tr_target or np.intersect1d(rows, test).size:
            raise ValueError("training set does not match LOTO protocol")
        jobs.append((t, 0))
        tr[t], te[t] = rows, test
    return jobs, tr, te


def _run_grouped_jobs(name: str, X, labels: np.ndarray, jobs: list, tr: dict, te: dict,
                      n_rows: int, pid: int, tag: int, dev, epochs: int, seed: int, n_tr: int, max_group: int) -> np.ndarray:
    import torch

    from .. import networks as deep

    pred = np.full((labels.shape[0], n_rows), -1, dtype=np.int8)
    if not jobs:
        return pred
    n_te = max(v.size for v in te.values())
    for i in range(0, len(jobs), max_group):
        idx = list(range(i, min(i + max_group, len(jobs))))
        rng = np.random.default_rng([segment.PAD_STREAM, int(pid), tag, i])
        rows = np.stack([segment._pad(tr[j], n_tr, rng) for j in idx])
        tests = np.stack([segment._pad(te[j], n_te, rng) for j in idx])
        Y = torch.as_tensor(labels[[jobs[j][1] for j in idx]], device=dev)
        out = deep.train_group_readouts(deep.MODELS[name], X, Y, rows, tests, seed, dev, epochs, (epochs,))
        for m, j in enumerate(idx):
            pred[jobs[j][1], te[j]] = out["pred_ep"][-1, m, :te[j].size]
        del Y
    return pred


def _prepare_segments(x: np.ndarray, n_seg: int = deap.N_SEG, seg_len: int = deap.SEG) -> np.ndarray:
    xz = (x - x.mean(axis=(0, 2), keepdims=True)) / (x.std(axis=(0, 2), keepdims=True) + 1e-12)
    return xz.reshape(x.shape[0], x.shape[1], n_seg, seg_len).transpose(0, 2, 1, 3).reshape(x.shape[0] * n_seg, x.shape[1], seg_len).astype(np.float32)


def _load_dir_map(folder: str | Path) -> dict[int, dict]:
    return {units.participant_of(f): units.load(f) for f in units.unit_files([str(folder)])}


def analyse_decomposition(ref_dir, a03_dir, f_dir, x1_dir, x2_dir, a03s_dir, fs_dir) -> dict:
    """Compute cohort decomposition aggregate (D1, D2, D3, R, F4) from seven unit directories."""
    ref_m, a03_m, f_m = _load_dir_map(ref_dir), _load_dir_map(a03_dir), _load_dir_map(f_dir)
    arm_m = {k: _load_dir_map(p) for k, p in (("x1", x1_dir), ("x2", x2_dir), ("a03s", a03s_dir), ("fs", fs_dir))}
    pids = sorted(set(ref_m) & set(a03_m) & set(f_m) & set.intersection(*(set(v) for v in arm_m.values())))
    if len(pids) < 2:
        raise ValueError("need at least two common participants across all seven unit directories")
    per: dict[str, dict[str, list]] = {n: {} for n in NETS}
    checks = {"participants": 0, "draws_identical": 0, "scored_rows_identical_pairs": 0}
    for pid in pids:
        ref_u, a03, f = ref_m[pid], a03_m[pid], f_m[pid]
        arms = {k: arm_m[k][pid] for k in ("x1", "x2", "a03s", "fs")}
        m = {"A03": unpack_masks(a03, "DW__"), "F": unpack_masks(f, "DG__"), **{k: unpack_masks(v, "") for k, v in arms.items()}}
        same = (
            all(np.array_equal(a, b) for a, b in zip(m["A03"], m["x1"]))
            and all(np.array_equal(a, b) for a, b in zip(m["A03"], m["a03s"]))
            and all(np.array_equal(a, b) for a, b in zip(m["F"], m["x2"]))
            and all(np.array_equal(a, b) for a, b in zip(m["F"], m["fs"]))
        )
        if not same:
            raise ValueError(f"draws differ between paired arms for participant index {pid}")
        checks["draws_identical"] += 1
        checks["participants"] += 1
        y = ref_u["y"].astype(np.int64)
        y_dg = y[ref_u["DG__trial"].astype(np.int64)]
        for n in NETS:
            ref_acc = float(np.mean(ref_u[f"DG__{n}__pred"][0].astype(np.int64) == y_dg))
            preds = {"A03": a03[f"DW__{n}__pred"], "F": f[f"DG__{n}__pred"], **{k: v[f"{n}__pred"] for k, v in arms.items()}}
            acc, bal, rows = {}, {}, {}
            for k, p in preds.items():
                yy, unit, thin, keep = m[k]
                pt, yt, t = thinned_predictions(p.astype(np.int64), yy, unit, thin, keep)
                acc[k], bal[k], rows[k] = float(np.mean(pt == yt)), balanced_accuracy(pt, yt), t
            if np.array_equal(rows["A03"], rows["x1"]) and np.array_equal(rows["F"], rows["x2"]):
                checks["scored_rows_identical_pairs"] += 1
            dd = per[n]
            for k, v in {
                "ref": ref_acc, "A03": acc["A03"], "F": acc["F"], "X1": acc["x1"], "X2": acc["x2"], "A03s": acc["a03s"], "Fs": acc["fs"],
                "D1_A03_minus_X1": acc["A03"] - acc["x1"], "D2_X2_minus_F": acc["x2"] - acc["F"], "D3_X1_minus_X2": acc["x1"] - acc["x2"],
                "R_A03s_minus_Fs": acc["a03s"] - acc["fs"], "F4_A03_minus_F": acc["A03"] - acc["F"],
                "X1_minus_ref": acc["x1"] - ref_acc, "X2_minus_ref": acc["x2"] - ref_acc,
                "A03s_minus_A03": acc["a03s"] - acc["A03"], "Fs_minus_F": acc["fs"] - acc["F"],
                "A03s_minus_ref": acc["a03s"] - ref_acc, "Fs_minus_ref": acc["fs"] - ref_acc,
                "D1_bal": bal["A03"] - bal["x1"], "D2_bal": bal["x2"] - bal["F"], "R_bal": bal["a03s"] - bal["fs"],
                "identity_residual": (acc["A03"] - acc["F"]) - ((acc["A03"] - acc["x1"]) + (acc["x1"] - acc["x2"]) + (acc["x2"] - acc["F"])),
            }.items():
                dd.setdefault(k, []).append(v)
    res = {"workflow": "deap-decompose-analyse", "status": "exploratory", "checks": checks,
           "networks": {n: {k: t_summary(v) for k, v in per[n].items()} for n in NETS}}
    e, s = res["networks"]["EEGNet"], res["networks"]["Shallow"]
    res["holm_EEGNet_R_D1_D2_greater"] = _holm({"R": e["R_A03s_minus_Fs"]["p_greater"], "D1": e["D1_A03_minus_X1"]["p_greater"],
                                                "D2": e["D2_X2_minus_F"]["p_greater"]})
    p1 = bool(e["R_A03s_minus_Fs"]["p_greater"] < 0.05)
    p2 = bool(_inside(e["D3_X1_minus_X2"], MARGIN) and _inside(s["D3_X1_minus_X2"], MARGIN))
    d1_pos, d2_pos = bool(e["D1_A03_minus_X1"]["p_greater"] < 0.05), bool(e["D2_X2_minus_F"]["p_greater"] < 0.05)
    d2_in = _inside(e["D2_X2_minus_F"], MARGIN)
    res["predictions"] = {"1_EEGNet_R_positive": p1, "2_D3_inside_pm2_both": p2, "3_EEGNet_D1_positive_and_D2_inside_pm2": bool(d1_pos and d2_in)}
    if not p1:
        reading = "seed: F-4 not replicated with a second seed; no mechanism claim"
    elif d1_pos and d2_in:
        reading = "segment split: the EEGNet gain needs training on the segment split; memorisation vs segment subsampling not identified"
    elif d2_pos and not d1_pos:
        reading = "training trials: the gain is an effect of training on more trials, unrelated to leakage; R19 amendment-07 attribution overturned"
    elif d1_pos and d2_pos:
        reading = "both contribute"
    else:
        reading = "not identified"
    res["reading_by_declared_rules"] = reading
    res["reference_yardstick_flag_X_more_than_2pp_above_ref"] = {
        n: bool(res["networks"][n]["X1_minus_ref"]["mean"] > MARGIN or res["networks"][n]["X2_minus_ref"]["mean"] > MARGIN)
        for n in NETS
    }
    return res


def analyse_loto(loto_dir, ref_dir, x1_dir, x2_dir) -> dict:
    """Compute cohort LOTO reference contrasts from y_loto, ref (DG dose 0), x1, and x2 unit directories."""
    lm, rm, x1m, x2m = _load_dir_map(loto_dir), _load_dir_map(ref_dir), _load_dir_map(x1_dir), _load_dir_map(x2_dir)
    pids = sorted(set(lm) & set(rm) & set(x1m) & set(x2m))
    if len(pids) < 2:
        raise ValueError("need at least two common participants across all four unit directories")
    per: dict[str, dict[str, list]] = {n: {} for n in NETS}
    checks = {"participants": 0, "all_rows_scored_both": 0, "labels_identical": 0}
    for pid in pids:
        u, ref_u = lm[pid], rm[pid]
        xs = {"x1": x1m[pid], "x2": x2m[pid]}
        y = u["y"].astype(np.int64)
        trial = u["unit"].astype(np.int64)
        if not np.array_equal(y, ref_u["y"].astype(np.int64)) or not np.array_equal(trial, ref_u["DG__trial"].astype(np.int64)):
            raise ValueError(f"labels or row order differ from the reference for participant index {pid}")
        checks["labels_identical"] += 1
        checks["participants"] += 1
        y_row = y[trial]
        ok_rows = True
        for n in NETS:
            py = u[f"{n}__pred"][0].astype(np.int64)
            pr = ref_u[f"DG__{n}__pred"][0].astype(np.int64)
            ok_rows &= bool((py >= 0).all() and (pr >= 0).all())
            acc_y, acc_r = float(np.mean(py == y_row)), float(np.mean(pr == y_row))
            bal_y, bal_r = balanced_accuracy(py, y_row), balanced_accuracy(pr, y_row)
            xacc = {}
            for k, v in xs.items():
                pt, yt, _ = thinned_predictions(v[f"{n}__pred"].astype(np.int64), *unpack_masks(v, ""))
                xacc[k] = float(np.mean(pt == yt))
            dd = per[n]
            for k, val in {"ref": acc_r, "Y": acc_y, "Y_minus_ref": acc_y - acc_r, "Y_minus_ref_bal": bal_y - bal_r,
                           "Y_minus_X1": acc_y - xacc["x1"], "Y_minus_X2": acc_y - xacc["x2"]}.items():
                dd.setdefault(k, []).append(val)
        checks["all_rows_scored_both"] += int(ok_rows)
    res = {"workflow": "deap-loto-analyse", "status": "exploratory", "checks": checks,
           "networks": {n: {k: t_summary(v) for k, v in per[n].items()} for n in NETS}}
    e, s = res["networks"]["EEGNet"]["Y_minus_ref"], res["networks"]["Shallow"]["Y_minus_ref"]
    p1 = bool(e["mean"] > 0 and e["p_greater"] < 0.05)
    p2 = _inside(s, MARGIN)
    res["predictions"] = {"1_EEGNet_Y_minus_ref_positive": p1, "2_Shallow_Y_minus_ref_inside_pm2": bool(p2)}
    if p1:
        reading = "supported: a design with no thinning and no leakage, equal rows and fixed class shares reproduces a gain over the five-fold reference (training-set gap)"
    elif e["lo"] >= -MARGIN and e["hi"] <= MARGIN:
        reading = "not supported: Y - ref inside +-2; the R20-X D2 gain stays not identified"
    elif e["mean"] < -MARGIN:
        reading = "not supported: Y - ref below -2; leave-one-trial-out has a cost of its own; not identified"
    else:
        reading = "not supported: prediction 1 not met and Y - ref not inside +-2; not identified"
    res["reading_by_declared_rules"] = reading
    return res


def run_decompose(a) -> int:
    out = Path(a.out)
    kind, fsys, design, s_off, tag = ARMS[a.arm]
    units.lock_params(out, {"workflow": "deap-decompose-run", "arm": a.arm, "runs": a.runs, "epochs": a.epochs,
                            "max_group": a.max_group, "numerics": a.numerics})
    torch, dev, nrec = numerics.setup(a)
    ids = [p for p in deap.PARTICIPANTS[:a.limit or None] if not units.unit_path(out, p).exists()]
    clock = runtime.Clock()
    for i, pid in enumerate(ids, 1):
        x, y = deap.load_participant(a.data, pid, "valence")
        seg = _prepare_segments(x)
        trial = np.repeat(np.arange(y.size), deap.N_SEG)
        fl = segment.folds(y, pid)
        d = stratified_thin_draws(y, trial, pid, a.runs) if kind == "a03" else foldstrat_thin_draws(y, trial, fl["DG"], pid, a.runs)
        fold = fl[fsys]
        jobs, tr, te, n_tr = decompose_jobs(design, fold, d, trial, a.runs)
        X = torch.as_tensor(seg, device=dev)
        labels = np.repeat(y[trial][None, :], a.runs + 1, axis=0).astype(np.int64)
        save = {"y": y.astype(np.int8), "unit": trial.astype(np.int32), "thin": d["thin"],
                "keep": np.packbits(d["keep"], axis=-1), "fold": fold.astype(np.int8), "fold_dg": fl["DG"].astype(np.int8),
                "n_jobs": np.int32(len(jobs)), "n_pad": np.int32(n_tr)}
        for name in NETS:
            p = _run_grouped_jobs(name, X, labels, jobs, tr, te, trial.size, pid, tag, dev, a.epochs, SEED0 + s_off + pid, n_tr, a.max_group)
            save[f"{name}__pred"] = p
        del X
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        units.atomic_savez(units.unit_path(out, pid), **save)
        print(f"arm {a.arm}: unit {i}/{len(ids)} done", flush=True)
    units.atomic_json(out / f"RUN_RECEIPT_{int(time.time())}.json",
                      {"workflow": "deap-decompose-run", "arm": a.arm, "units": len(ids), "runs": a.runs,
                       "epochs": a.epochs, "max_group": a.max_group, **clock.read(), **nrec})
    return 0


def run_loto(a) -> int:
    out = Path(a.out)
    units.lock_params(out, {"workflow": "deap-loto-run", "epochs": a.epochs, "max_group": a.max_group,
                            "per_trial": a.per_trial, "numerics": a.numerics})
    torch, dev, nrec = numerics.setup(a)
    ids = [p for p in deap.PARTICIPANTS[:a.limit or None] if not units.unit_path(out, p).exists()]
    clock = runtime.Clock()
    for i, pid in enumerate(ids, 1):
        x, y = deap.load_participant(a.data, pid, "valence")
        seg = _prepare_segments(x)
        trial = np.repeat(np.arange(y.size), deap.N_SEG)
        jobs, tr, te = loto_jobs(y, trial, pid, per_trial=a.per_trial)
        n_tr = a.per_trial * int(y.size)
        X = torch.as_tensor(seg, device=dev)
        labels = y[trial][None, :].astype(np.int64)
        save = {"y": y.astype(np.int8), "unit": trial.astype(np.int32), "n_jobs": np.int32(len(jobs)), "n_tr": np.int32(n_tr)}
        for name in NETS:
            p = _run_grouped_jobs(name, X, labels, jobs, tr, te, trial.size, pid, LOTO_PAD_TAG, dev, a.epochs, SEED0 + pid, n_tr, a.max_group)
            if (p < 0).any():
                raise FloatingPointError("unscored segment in LOTO output")
            save[f"{name}__pred"] = p
        del X
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        units.atomic_savez(units.unit_path(out, pid), **save)
        print(f"loto: unit {i}/{len(ids)} done", flush=True)
    units.atomic_json(out / f"RUN_RECEIPT_{int(time.time())}.json",
                      {"workflow": "deap-loto-run", "units": len(ids), "epochs": a.epochs,
                       "max_group": a.max_group, **clock.read(), **nrec})
    return 0


def run_decompose_analyse(a) -> int:
    res = analyse_decomposition(a.ref, a.a03, a.f, a.x1, a.x2, a.a03s, a.fs)
    units.atomic_json(a.out, res)
    print(f"participants: {res['checks']['participants']}; predictions: {json.dumps(res['predictions'])}")
    return 0


def run_loto_analyse(a) -> int:
    res = analyse_loto(a.loto, a.ref, a.x1, a.x2)
    units.atomic_json(a.out, res)
    print(f"participants: {res['checks']['participants']}; predictions: {json.dumps(res['predictions'])}")
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("deap-decompose-analyse", help="exploratory: DEAP reference decomposition from saved units",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--ref", required=True, help="DEAP network swap units (DG dose 0 reference)")
    p.add_argument("--a03", required=True, help="stratified DW thinning units")
    p.add_argument("--f", required=True, help="fold-stratified DG thinning units")
    p.add_argument("--x1", required=True, help="arm x1 units")
    p.add_argument("--x2", required=True, help="arm x2 units")
    p.add_argument("--a03s", required=True, help="arm a03s (second-seed DW) units")
    p.add_argument("--fs", required=True, help="arm fs (second-seed DG) units")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_decompose_analyse)

    p = sub.add_parser("deap-loto-analyse", help="exploratory: DEAP leave-one-trial-out reference analysis from saved units",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--loto", required=True, help="LOTO units")
    p.add_argument("--ref", required=True, help="DEAP network swap units (DG dose 0 reference)")
    p.add_argument("--x1", required=True, help="arm x1 units")
    p.add_argument("--x2", required=True, help="arm x2 units")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_loto_analyse)

    p = sub.add_parser("deap-decompose-run", help="exploratory: train one DEAP decomposition arm (GPU recommended)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--data", required=True, help="DEAP data_preprocessed_python folder")
    p.add_argument("--arm", choices=sorted(ARMS), required=True)
    p.add_argument("--runs", type=int, default=RUNS)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max-group", type=int, default=segment.NET_MAX_GROUP)
    p.add_argument("--limit", type=int, default=0)
    numerics.add_arguments(p)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_decompose)

    p = sub.add_parser("deap-loto-run", help="exploratory: train DEAP leave-one-trial-out reference (GPU recommended)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--data", required=True, help="DEAP data_preprocessed_python folder")
    p.add_argument("--per-trial", type=int, default=LOTO_PER_TRIAL)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max-group", type=int, default=segment.NET_MAX_GROUP)
    p.add_argument("--limit", type=int, default=0)
    numerics.add_arguments(p)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_loto)
