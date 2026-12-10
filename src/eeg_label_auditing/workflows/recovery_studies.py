"""Recovery analyses over complete unit directories: one cohort-level JSON per study (no participant-level output).

Study kinds (recovery.py): classical (tests C0-C5 of the confirmatory classical refits; refits-classical units, plus
the TS+MLP units if present), network (final epoch, readouts per epoch, best-test-epoch path S and S0; refits-network
units), segment (DEAP band power at q = 0.05, DEAP networks at q = 0.10), copies (HS-Stroke), lowdose (F1 low dose and
F3 exact-count flips against the base refits). --variant chooses the estimator fed into the rules (R = the reported analyses);
--compare checks every numeric leaf of the chosen subtrees against a reference JSON (absolute tolerance 1e-9).
"""

from __future__ import annotations

import argparse
import json
import warnings

import numpy as np

from .. import recovery as es
from .. import runtime, units

TREES = {"classical": ["C0", "C1", "C2", "C3", "C4", "C5"],
         "network": [("all", "H0"), ("all", "leaky_cells"), ("all", "H6_selectivity"), ("all", "H7_leak_strength"),
                     ("per_epoch", "H8_training_budget"), ("per_epoch", "H9_best_test_epoch")],
         "segment": ["C_H0", "cells", "majority_class_share"], "copies": ["cells", "rows", "by_copies"],
         "lowdose": ["F1_low_dose", "F3_exact_count_flips"]}


def study(kind: str, dirs: list[str], v: str = "R", epochs_dirs=None, q: float = 0.05, f1=None, f3=None) -> dict:
    if kind == "classical":
        merged: dict[int, dict] = {}
        for d in dirs:
            for pid, u in es.iter_units([d]):
                merged.setdefault(pid, {}).update(es.classical_participant(u))
        return es.classical_tests([merged[p] for p in sorted(merged)], v)
    if kind == "network":
        fin = [es.network_participant(u) for _, u in es.iter_units(dirs)]
        epu = [e for e in (es.network_epoch_participant(u) for _, u in es.iter_units(epochs_dirs or dirs)) if e]
        if not epu:                    # final-epoch-trainer units only: no per-epoch read-outs, so no H8/H9
            return {"all": es.network_final(fin, v),
                    "per_epoch": {"n_participants": 0, "note": "no per-epoch read-outs in these units; H8/H9 not computed "
                                                               "(give --epochs-units with read-out units)"}}
        return {"all": es.network_final(fin, v), "per_epoch": es.network_epochs(epu, v)}
    if kind == "segment":
        per, ys = [], []
        for _, u in es.iter_units(dirs, check="all"):
            per.append(es.c_participant(u, q))
            ys.append(u["y"].astype(np.float64))
        return es.module_c(per, ys, v)
    if kind == "copies":
        return es.module_d([es.d_participant(u) for _, u in es.iter_units(dirs, check="all")], v)
    base = {pid: u for pid, u in es.iter_units(dirs, check="all")}
    b05 = {pid: es.f_cells(u, 0.05) for pid, u in base.items()}
    b5 = {pid: es.f_cells(u, 0.5, tags=("G500",)) for pid, u in base.items()}
    low = {pid: es.f_cells(u, 0.0125) for pid, u in es.iter_units(f1, check="all")}
    ex = dict(es.iter_units(f3, check="all"))
    p1, p3 = sorted(set(base) & set(low)), sorted(set(base) & set(ex))
    e_by_q = {qq: [es.f_cells(ex[p], qq, tags=("G500",)) for p in p3] for qq in (0.05, 0.5)}
    b_by_q = {0.05: [b05[p] for p in p3], 0.5: [b5[p] for p in p3]}
    return {"F1_low_dose": es.module_f1([b05[p] for p in p1], [low[p] for p in p1], v),
            "F3_exact_count_flips": es.module_f3(e_by_q, b_by_q, v)}


def compare(kind: str, res: dict, ref: dict) -> dict:
    out = {}
    for t in TREES[kind]:
        path = t if isinstance(t, tuple) else (t,)
        a, b = res, ref
        for k in path:
            a, b = a[k], b[k]
        c = es.compare(a, b)
        out[".".join(path)] = {"compared_leaves": c["compared"], "max_abs_diff": c["max_abs_diff"],
                               "mismatches": len(c["mismatches"]), "reference_leaves_not_recomputed": len(c["historical_only"])}
    return {"trees": out, "pass": all(v["mismatches"] == 0 for v in out.values())}


def add_parser(sub) -> None:
    p = sub.add_parser("recovery", help="recovery analyses of own-label refits (cohort aggregates)", description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=tuple(TREES), required=True)
    p.add_argument("--units", nargs="+", required=True, metavar="DIR", help="unit directories (merged per participant)")
    p.add_argument("--epochs-units", nargs="+", default=None, metavar="DIR", help="network: units for the per-epoch analysis")
    p.add_argument("--lowdose-units", nargs="+", default=None, metavar="DIR", help="lowdose: F1 units")
    p.add_argument("--exact-units", nargs="+", default=None, metavar="DIR", help="lowdose: F3 units")
    p.add_argument("--q", type=float, default=0.05, help="segment: dose of the analysed refits (0.05 band power, 0.10 networks)")
    p.add_argument("--variant", choices=es.VARIANTS, default="R")
    p.add_argument("--compare", default=None, help="reference JSON with the same subtrees")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run)


def run(a) -> int:
    warnings.filterwarnings("ignore")
    clock = runtime.Clock()
    if a.kind == "lowdose" and not (a.lowdose_units and a.exact_units):
        raise SystemExit("--kind lowdose needs --lowdose-units and --exact-units")
    res = study(a.kind, a.units, a.variant, a.epochs_units, a.q, a.lowdose_units, a.exact_units)
    res = json.loads(json.dumps(res, default=units._jsonable))
    if a.compare:
        res["comparison"] = compare(a.kind, res, json.loads(open(a.compare, encoding="utf-8").read()))
        print(f"comparison: {'PASS' if res['comparison']['pass'] else 'FAIL'}", flush=True)
    res["compute"] = clock.read()
    units.atomic_json(a.out, res)
    return 0 if not a.compare or res["comparison"]["pass"] else 1
