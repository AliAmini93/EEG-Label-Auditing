"""cancellation: can flips that conserve class totals hide a weak leak? (exploratory; the historical analysis declared its
predictions before it was run). Input: units of `refits-lowdose --module F4` (G2000 and N2000, four decoders, refit 0,
then 0.05 x 20 and 0.5 x 4 with independent flips, then the same doses with exact-count flips).

Per participant, decoder, route, mode and dose: the pooled own-label contrast tau (congruent minus conflicting trial
accuracy over the refits of that dose, refit 0 plus the refits of that mode) and the refit-0 accuracy a0. Cohort, per
dose|decoder cell: reference_a0_G2000, inflation_a0 (N2000 - G2000 refit-0 accuracy), one-sided t tests (mean, 95 %
t interval, p_greater, p_less, n_positive) of tau on N2000 (independent, exact count, and their paired difference)
and on G2000 (both modes). Holm over the 8 cells of a cohort for three families: the N2000 difference (holm_p) and
N2000 detection under each mode (holm_p_detect). No Holm on the G2000 fields (as in the historical analysis).

Keys follow the historical aggregate; it held no wall time of the refits here. The historical run saved no units, so
parity with its aggregate needs a full rerun on the real stores (not done for this package).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .. import designs as ds
from .. import recovery as es
from .. import scoring, stats, units

DECODERS = ("TSLR", "TSSVM", "MDM", "CSPLDA")
TAGS = ("G2000", "N2000")


def participant(pid: int, u: dict, check_design: bool = True) -> dict:
    if "flip_mode" not in u:
        raise ValueError("units lack flip_mode: run refits-lowdose --module F4")
    y, flip, dose, mode = u["y"].astype(np.int64), u["flip"].astype(bool), u["dose"], u["flip_mode"].astype(np.int64)
    if check_design:
        f, d, m = ds.f4_flips(y, pid)
        if not (np.array_equal(f, flip) and np.allclose(d, dose) and np.array_equal(m, mode)):
            raise RuntimeError(f"participant {pid}: stored flips differ from the F4 design")
    out = {}
    for tag in TAGS:
        trial = u[f"{tag}__trial"].astype(np.int64)
        for d in DECODERS:
            pred = u[f"{tag}__{d}__pred"]
            for m, name in enumerate(ds.F4_MODES):
                r = np.concatenate([[0], np.flatnonzero(mode == m)])
                S = scoring.unit_scores(pred[r], y, trial)
                for q, _ in ds.F4_DOSES:
                    runs = np.flatnonzero(np.isclose(dose[r], q))
                    out[tag, d, name, q] = (scoring.pooled(S[runs], flip[r][runs])["tau"], float(S[0].mean()))
    return out


def analyse(res: list[dict], cohort: str) -> dict:
    tau = lambda tag, d, m, q: np.array([r[tag, d, m, q][0] for r in res])                      # noqa: E731
    one = lambda x: stats.one_sided(x, with_t=False, with_less=True)                             # noqa: E731
    out = {"status": "EXPLORATORY (predictions declared before the historical run); recomputed with eeg_label_auditing",
           "cohort": cohort, "n_participants": len(res), "doses": [list(x) for x in ds.F4_DOSES], "cells": {}}
    p_lower, p_ind, p_ex = {}, {}, {}
    for q, _ in ds.F4_DOSES:
        for d in DECODERS:
            ti, te = tau("N2000", d, "bernoulli", q), tau("N2000", d, "exact", q)
            gi, ge = tau("G2000", d, "bernoulli", q), tau("G2000", d, "exact", q)
            key = f"{q}|{d}"
            out["cells"][key] = {
                "reference_a0_G2000": stats.mean_ci([r["G2000", d, "bernoulli", q][1] for r in res]),
                "inflation_a0": stats.mean_ci([r["N2000", d, "bernoulli", q][1] - r["G2000", d, "bernoulli", q][1] for r in res]),
                "tau_N2000_independent": one(ti), "tau_N2000_exact_count": one(te),
                "N2000_independent_minus_exact_count": one(ti - te),
                "tau_G2000_independent": one(gi), "tau_G2000_exact_count": one(ge)}
            p_lower[key] = out["cells"][key]["N2000_independent_minus_exact_count"]["p_greater"]
            p_ind[key] = out["cells"][key]["tau_N2000_independent"]["p_greater"]
            p_ex[key] = out["cells"][key]["tau_N2000_exact_count"]["p_greater"]
    for name, ps, field in (("holm_p", p_lower, "N2000_independent_minus_exact_count"), ("holm_p_detect", p_ind, "tau_N2000_independent"),
                            ("holm_p_detect", p_ex, "tau_N2000_exact_count")):
        for key, p in stats.holm(ps).items():
            out["cells"][key][field][name] = p
    return out


def run(a) -> int:
    t0 = time.time()
    res = [participant(pid, u, not a.no_design_check) for pid, u in es.iter_units(a.units, check="design")]
    if len(res) < 2:
        raise SystemExit("need at least two participants")
    out = analyse(res, a.cohort)
    units.atomic_json(a.out, out)
    holm_red = sum(c["N2000_independent_minus_exact_count"]["holm_p"] < 0.05 for c in out["cells"].values())
    holm_det = sum(c["tau_N2000_exact_count"]["holm_p_detect"] < 0.05 for c in out["cells"].values())
    print(f"{len(res)} participants; Holm < 0.05: reduction {holm_red}/8, exact-count detection {holm_det}/8 "
          f"({time.time() - t0:.0f} s)")
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("cancellation", help="F4 cancellation check: independent against exact-count flips on N2000/G2000",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--units", nargs="+", required=True, metavar="DIR", help="units of refits-lowdose --module F4")
    p.add_argument("--cohort", required=True, help="cohort label written to the output")
    p.add_argument("--no-design-check", action="store_true", help="do not recompute the F4 flips from the stream")
    p.add_argument("--out", required=True, help="output JSON")
    p.set_defaults(func=run)
