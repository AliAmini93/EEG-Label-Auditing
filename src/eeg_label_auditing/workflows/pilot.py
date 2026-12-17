"""pilot: cohort cells of the Lee2019 development pilot (14 participants; exploratory, design abandoned after it).

Input: units of `refits-classical --stage pilot --refits "" --scheme partition_v1` (the first pilot) or
`--scheme bernoulli_v2` (its amendment). Per route, decoder and dose: the pooled arm accuracies (trial scores against the
true label, pooled over refit x trial), tau = congruent - conflicting, the run-level one-sided t test over per-refit
contrasts, and refit-0 accuracy. Cohort: mean with a 95 % t interval of a0, a_cong, a_conf and tau; counts of tau > 0,
of p < 0.05 and of p > 0.95; whether the route is a reference by design (G500, G1000, G2000, Sin). The summary gives the
range of tau over the reference cells at chosen doses (the manuscript cites q = 0.1 and 0.2 of the first pilot).

Only the `cells` block of the historical analysis is ported. Its recovery, multi-dose, ranking and beta blocks were
not cited and are not ported. The historical units are private; this command was checked against the historical
code on synthetic units only.
"""

from __future__ import annotations

import argparse

import numpy as np

from .. import designs as ds
from .. import recovery as es
from .. import stats, units


def participant(u: dict) -> dict:
    y, dose, flip = u["y"].astype(np.int64), u["dose"], u["flip"].astype(bool)
    doses = sorted(float(q) for q in np.unique(dose) if q > 0)
    out = {}
    for key in [k for k in u if k.endswith("__pred")]:
        tag, d = key.split("__")[:2]
        trial = u[f"{tag}__trial"].astype(np.int64)
        for q in doses:
            out[tag, d, q] = es.unit_cell(u[key], y, trial, flip, dose, q)
    return out


def analyse(per: list[dict], ref_doses=(0.1, 0.2)) -> dict:
    keys = sorted(per[0])
    if any(sorted(p) != keys for p in per):
        raise ValueError("units do not share the same routes, decoders and doses")
    col = lambda k, f: np.array([p[k][f] for p in per])                                         # noqa: E731
    cells = {}
    for k in keys:
        tag, d, q = k
        p = col(k, "p_run")
        cells[f"{tag}|{d}|{q}"] = {
            "a0": stats.mean_ci(col(k, "a0")), "a_cong": stats.mean_ci(col(k, "a_cong")), "a_conf": stats.mean_ci(col(k, "a_conf")),
            "tau": stats.mean_ci(col(k, "tau")), "tau_positive": int((col(k, "tau") > 0).sum()),
            "reject_05_one_sided": int((p < 0.05).sum()), "reject_05_lower_tail": int((p > 0.95).sum()),
            "leak_free_by_design": tag in ds.REFERENCE_OF.values()}
    doses = sorted({k[2] for k in keys})
    ref = [c["tau"]["mean"] for name, c in cells.items() if c["leak_free_by_design"] and float(name.rsplit("|", 1)[1]) in ref_doses]
    summary = {"reference_doses": list(ref_doses), "reference_cells": len(ref),
               "reference_tau_negative": int(sum(v < 0 for v in ref)),
               "reference_tau_min": float(min(ref)) if ref else float("nan"), "reference_tau_max": float(max(ref)) if ref else float("nan")}
    return {"n_participants": len(per), "doses": doses, "cells": cells, "reference_summary": summary,
            "not_ported": ["recovery", "recovery_multi_dose", "ranking", "beta_by_dose"]}


def run(a) -> int:
    per = [participant(u) for _, u in es.iter_units(a.units, check="design")]
    if len(per) < 2:
        raise SystemExit("need at least two participants")
    out = analyse(per, tuple(float(x) for x in a.reference_doses.split(",")))
    units.atomic_json(a.out, out)
    s = out["reference_summary"]
    print(f"{out['n_participants']} participants; reference tau < 0 in {s['reference_tau_negative']}/{s['reference_cells']} cells "
          f"at q = {a.reference_doses} (range {100 * s['reference_tau_min']:+.2f} to {100 * s['reference_tau_max']:+.2f} pp)")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("pilot", help="cohort cells of the Lee2019 development pilot (exploratory)", description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--units", nargs="+", required=True, metavar="DIR", help="units of refits-classical --stage pilot")
    p.add_argument("--reference-doses", default="0.1,0.2", help="doses of the reference summary")
    p.add_argument("--out", required=True, help="output JSON")
    p.set_defaults(func=run)
