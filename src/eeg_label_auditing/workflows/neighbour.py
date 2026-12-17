"""Exploratory checks of temporal label structure (no protocol was declared for either historical analysis).

neighbour-labels   rescoring of existing refit units (no fitting). At dose 0.05, for G500 and W500 cells: the own-label
                   effect; for lags 1-3, the mean score of intact trials whose only flipped neighbour within +/-3 positions
                   of the same recording run sits at that lag, minus the mean score of intact trials with no flipped
                   neighbour within +/-3; and, in the unmodified refit (true labels), trials whose two lag-k neighbours
                   both share the trial's label minus trials whose two lag-k neighbours both differ (observational). Each
                   unit directory is processed on its own; a participant with the same route and decoder in two
                   directories is an error (it would count twice).
blocked-reference  trial-grouped G500 reference refitted on the true labels (dose 0) with its random stratified folds
                   and with contiguous folds (fifths of every recording run in acquisition order, not class-stratified);
                   TS+LR, TS+SVM, MDM, TS+1NN; window-level accuracy; cohort random - contiguous.

Both were checked against the historical code on synthetic inputs only; their archived aggregates were made from
private units and stores, so real-data parity is not verified here.
"""

from __future__ import annotations

import argparse
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import decoders as dec
from .. import designs as ds
from .. import runtime, scoring, stats, units
from ..data import stores

Q, LAGS = 0.05, (1, 2, 3)
BLOCK_DECODERS = ("TSLR", "TSSVM", "MDM", "TS1NN")


def neighbour_flags(flip: np.ndarray, rec_run: np.ndarray, lag: int) -> np.ndarray:
    """(n_runs, n_trials) bool: a trial exactly `lag` positions away in the same recording run was flipped."""
    out = np.zeros_like(flip)
    same = rec_run[lag:] == rec_run[:-lag]
    out[:, lag:] |= flip[:, :-lag] & same[None, :]
    out[:, :-lag] |= flip[:, lag:] & same[None, :]
    return out


def same_label_neighbours(y: np.ndarray, rec_run: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Per trial: how many of its (up to two) lag-k neighbours in the same run share its TRUE label; how many exist."""
    same, cnt = np.zeros(y.size), np.zeros(y.size)
    ok = rec_run[lag:] == rec_run[:-lag]
    e = (y[lag:] == y[:-lag]) & ok
    same[lag:] += e
    cnt[lag:] += ok
    same[:-lag] += e
    cnt[:-lag] += ok
    return same, cnt


def neighbour_participant(u: dict) -> dict:
    """{(tag, decoder): per-participant values} of one unit; {} if the unit has no rec_run."""
    if "rec_run" not in u:
        return {}
    y, dose, flip, rec = u["y"].astype(np.int64), u["dose"], u["flip"].astype(bool), u["rec_run"].astype(np.int64)
    runs = np.flatnonzero(np.isclose(dose, Q))
    f = flip[runs]
    near = {k: neighbour_flags(f, rec, k) for k in LAGS}
    none = ~np.any([near[k] for k in LAGS], axis=0) & ~f
    out = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        warnings.filterwarnings("ignore", "invalid value encountered in scalar divide", RuntimeWarning)
        for key in [k for k in u if k.endswith("__pred")]:
            tag, d = key.split("__")[:2]
            if tag not in ("G500", "W500"):
                continue
            s_all = scoring.unit_scores(u[key], y, u[f"{tag}__trial"].astype(np.int64))
            s, s0 = s_all[runs], s_all[0]
            base = s[none].mean()
            r = {"own": s[~f].mean() - s[f].mean()}
            for k in LAGS:
                only = near[k] & ~f & ~np.any([near[j] for j in LAGS if j != k], axis=0)
                r[f"lag{k}"] = s[only].mean() - base
                r[f"n_lag{k}"] = float(only.sum())
                same, cnt = same_label_neighbours(y, rec, k)
                both = cnt == 2
                r[f"ctx{k}"] = s0[both & (same == 2)].mean() - s0[both & (same == 0)].mean()
            out[tag, d] = r
    return out


def neighbour_cohort(rows: dict, cohort: str, inputs: list[str]) -> dict:
    res = {"cohort": cohort, "inputs": inputs, "status": "EXPLORATORY; existing unit files", "dose": Q, "cells": {}}
    for (tag, d), rs in sorted(rows.items()):
        res["cells"][f"{tag}|{d}"] = {"n": len(rs), "own_label_effect": stats.mean_ci([r["own"] for r in rs]),
                                      **{f"neighbour_lag{k}_flipped_minus_none": stats.mean_ci([r[f"lag{k}"] for r in rs]) for k in LAGS},
                                      **{f"dose0_both_lag{k}_neighbours_same_label_minus_both_other": stats.mean_ci([r[f"ctx{k}"] for r in rs])
                                         for k in LAGS},
                                      "intact_trial_observations_with_only_a_lag1_neighbour_flipped": float(np.mean([r["n_lag1"] for r in rs]))}
    return res


def run_neighbour(a) -> int:
    rows: dict = {}
    seen: set = set()
    for d in a.units:                                                     # each directory on its own
        files = units.unit_files([d])
        for f in files:
            pid = units.participant_of(f)
            for k, r in neighbour_participant(units.load(f)).items():
                if (pid, k) in seen:                                      # one participant never counts twice in a cell
                    raise SystemExit(f"error: participant {pid} has {k[0]}|{k[1]} predictions in more than one --units directory")
                seen.add((pid, k))
                rows.setdefault(k, []).append(r)
    if not rows:
        raise SystemExit("no G500/W500 predictions with rec_run in the given units")
    res = neighbour_cohort(rows, a.cohort, [Path(d).name for d in a.units])
    units.atomic_json(a.out, res)
    g = [abs(c[f"neighbour_lag{k}_flipped_minus_none"]["mean"]) for key, c in res["cells"].items() if key.startswith("G500|") for k in LAGS]
    print(f"{len(res['cells'])} cells; largest |neighbour effect| on G500 {100 * max(g):.2f} pp" if g else f"{len(res['cells'])} cells")
    return 0


def contiguous_folds(rec_run: np.ndarray) -> np.ndarray:
    """Fold of every trial: contiguous fifths of its recording run in stored (acquisition) order."""
    blk = np.empty(rec_run.size, dtype=np.int64)
    for r in np.unique(rec_run):
        i = np.flatnonzero(rec_run == r)
        blk[i] = (np.arange(i.size) * 5) // i.size
    return blk


def blocked_participant(args) -> dict:
    pid, store = args
    runtime.quiet_known_warnings()
    y, rec_run, covs = stores.load_participant(store, pid)
    trial, off, fold_rand = ds.folds("G500", y, rec_run, pid)
    blk = contiguous_folds(rec_run)
    out = {}
    for name, fold in (("random", fold_rand), ("contiguous", blk[trial])):
        for d, (pred, _) in dec.run_pipeline(covs[trial, off], fold, y[None, trial], BLOCK_DECODERS).items():
            out[name, d] = float((pred[0] == y[trial]).mean())
    return out


def blocked_cohort(per: list[dict], cohort: str) -> dict:
    res = {"cohort": cohort, "n_participants": len(per), "status": "EXPLORATORY", "pipeline": "trial-grouped, five windows, dose 0",
           "decoders": {}}
    for d in BLOCK_DECODERS:
        r, c = np.array([u["random", d] for u in per]), np.array([u["contiguous", d] for u in per])
        res["decoders"][d] = {"random_folds": stats.mean_ci(r), "contiguous_block_folds": stats.mean_ci(c),
                              "random_minus_contiguous": stats.mean_ci(r - c), "participants_with_positive_difference": int((r > c).sum())}
    return res


def run_blocked(a) -> int:
    t0 = time.time()
    ids = stores.participants(a.store)[:a.limit or None]
    with Pool(min(a.workers, len(ids)), initializer=runtime.be_nice) as pool:
        per = pool.map(blocked_participant, [(p, a.store) for p in ids])
    res = blocked_cohort(per, a.cohort)
    units.atomic_json(a.out, res)
    print(" ".join(f"{d}: {100 * x['random_minus_contiguous']['mean']:+.2f} pp" for d, x in res["decoders"].items()),
          f"({time.time() - t0:.0f} s)")
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("neighbour-labels", help="exploratory: effect of flipped temporal neighbours (rescoring of refit units)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--units", nargs="+", required=True, metavar="DIR", help="refit units with rec_run and a 0.05 dose")
    p.add_argument("--cohort", required=True)
    p.add_argument("--out", required=True, help="output JSON")
    p.set_defaults(func=run_neighbour)
    p = sub.add_parser("blocked-reference", help="exploratory: G500 reference with random against contiguous folds (CPU)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--store", required=True)
    p.add_argument("--cohort", required=True, help="cohort label written to the output")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True, help="output JSON")
    p.set_defaults(func=run_blocked)
