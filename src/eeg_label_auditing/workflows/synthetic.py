"""Synthetic end-to-end demonstration (CPU, a few seconds). SYNTHETIC DATA: no number here is a result of the study.

Builds a small covariance window store with a planted own-label path: every trial carries its own covariance
"fingerprint" shared by its five windows, so a window-level route (W500) lets a decoder recognise the trial and
reproduce its assigned label, while the trial-grouped reference (G500) cannot. Then: own-label refits (refit 0, LD
refits at q = 0.05, q = 0.5 refits) -> scores against the true label -> per-participant cells -> cohort own-label
effect per route, LD and IRL decisions with a paired comparison (Newcombe method 10 + exact McNemar), and the recovery
estimators E* and MIX against the trial-grouped reference route.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import matched, scoring, stats, units, windowing
from ..data import stores
from . import refits as rf


def make_store(out: str | Path, participants: int = 8, trials: int = 40, channels: int = 6, samples: int = 128,
               fingerprint: float = 1.2, signal: float = 0.35, seed: int = 0) -> dict:
    """Write meta.npz and covs.npy (participants x trials rows, 5 windows) to out. Labels balanced within 2 runs."""
    rng = np.random.default_rng([4242, seed])
    meta, covs = [], []
    for p in range(1, participants + 1):
        mix = np.linalg.qr(rng.standard_normal((channels, channels)))[0]
        for t in range(trials):
            run, lab = 1 + t // (trials // 2), 1 + (t % 2)
            gain = np.ones(channels)
            gain[0 if lab == 1 else 1] += signal                                  # class signal: one channel's power
            fp = np.exp(fingerprint * rng.standard_normal(channels))               # trial fingerprint (shared by windows)
            w = []
            for _ in range(5):
                x = (mix * (gain * fp)) @ rng.standard_normal((channels, samples))
                w.append(windowing.oas(x.T))
            covs.append(np.stack(w))
            meta.append((p, run, t % (trials // 2), lab, 0))
    parts = [{"meta": np.asarray(meta, dtype=np.int64), "covs": np.stack(covs)}]
    return stores.assemble(parts, out, kinds=("covs",))


def summarize(unit_dir: str | Path, k_ld: int, k_irl: int) -> dict:
    per = {}
    for f in units.unit_files(unit_dir):
        u = units.load(f)
        y, flip, dose = u["y"].astype(np.int64), u["flip"].astype(bool), u["dose"]
        for key in [k for k in u if k.endswith("__pred")]:
            tag, d = key.split("__")[:2]
            trial = u[f"{tag}__trial"].astype(np.int64)
            S = scoring.unit_scores(u[key], y, trial)
            c = scoring.cell(S, flip, dose, 0.05, trial.size / y.size)
            ld, q5 = np.flatnonzero(np.isclose(dose, 0.05)), np.flatnonzero(np.isclose(dose, 0.5))
            rec = scoring.recovery(c["a_cong"], c["a_conf"], c["a0"], c["n_cong"] * c["w"], c["n_conf"] * c["w"])
            per.setdefault((tag, d), []).append({
                "tau": c["tau"], "a0": c["a0"], "E_star": rec["E_star"], "MIX": rec["MIX"],
                "ld": matched.decide(matched.rr_runs(S[ld], flip[ld]), k_ld)["detect"],
                "irl": matched.decide(matched.assigned_runs(S[q5], flip[q5]), k_irl)["detect"]})
    out = {"label": "SYNTHETIC DATA - demonstration only, not a result of the study", "cells": {}}
    for (tag, d), rows in sorted(per.items()):
        ref = per.get((rf.ds.REFERENCE_OF.get(tag, tag), d))
        cell = {"n": len(rows), "own_label_effect_tau": stats.one_sided([r["tau"] for r in rows]),
                "LD_vs_IRL": matched.paired([r["ld"] for r in rows], [r["irl"] for r in rows])}
        if tag in rf.ds.REFERENCE_OF and ref:
            a_ref = np.array([r["a0"] for r in ref])
            cell["leaky_error"] = stats.mean_ci(np.array([r["a0"] for r in rows]) - a_ref)
            cell["E_star_error"] = stats.mean_ci(np.array([r["E_star"] for r in rows]) - a_ref)
            cell["MIX_error"] = stats.mean_ci(np.array([r["MIX"] for r in rows]) - a_ref)
        out["cells"][f"{tag}|{d}"] = cell
    return out


def add_parser(sub) -> None:
    p = sub.add_parser("synthetic-demo", help="synthetic end-to-end demonstration (CPU; synthetic data only)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="working folder (store, units, summary.json)")
    p.add_argument("--participants", type=int, default=8)
    p.add_argument("--decoders", default="TSLR,TS1NN")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=run)


def run(a) -> int:
    out = Path(a.out)
    make_store(out / "store", participants=a.participants, seed=a.seed)
    ns = argparse.Namespace(store=str(out / "store"), cohort="dreyer2023", stage="all", out=str(out / "units"),
                            decoders=a.decoders, pipelines="G500,W500", no_selection=True, scheme="bernoulli_v2",
                            refits="0.05:8,0.5:4", workers=a.workers, limit=0)
    rf.run_classical(ns)
    res = summarize(out / "units", k_ld=8, k_irl=4)
    units.atomic_json(out / "summary.json", res)
    for k, c in res["cells"].items():
        print(f"{k}: tau {c['own_label_effect_tau']['mean']:+.3f} (p {c['own_label_effect_tau']['p_greater']:.3g}); "
              f"LD {c['LD_vs_IRL']['p_A']:.2f} vs IRL {c['LD_vs_IRL']['p_B']:.2f}")
    print("SYNTHETIC DATA - not a result of the study")
    return 0
