"""pilot: cohort cells (and optional full exploratory blocks) of the Lee2019 development pilot (14 participants;
exploratory, design abandoned after it).

Input: units of `refits-classical --stage pilot --refits "" --scheme partition_v1` (the first pilot) or
`--scheme bernoulli_v2` (its amendment). Per route, decoder and dose: the pooled arm accuracies (trial scores against the
true label, pooled over refit x trial), tau = congruent - conflicting, the run-level one-sided t test over per-refit
contrasts, and refit-0 accuracy. Cohort: mean with a 95 % t interval of a0, a_cong, a_conf and tau; counts of tau > 0,
of p < 0.05 and of p > 0.95; whether the route is a reference by design (G500, G1000, G2000, Sin). The summary gives the
range of tau over the reference cells at chosen doses (the manuscript cites q = 0.1 and 0.2 of the first pilot).

Default output contains only the cited `cells` block. Passing `--full` also computes the uncited exploratory blocks
(`recovery`, `recovery_multi_dose`, `ranking`, `beta_by_dose`) following the committed pilot-v2 analysis script.
Note on provenance: the archived first-pilot aggregate (`partition_v1`) was written by an earlier uncommitted revision
before `shift_*_probit` and `score_mid` were added; those keys are absent from that archived JSON, and `--full` never
fabricates historical files (it notes `schema: "committed_pilot_v2"` in the output).
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.special import expit, logit, ndtr, ndtri

from .. import designs as ds
from .. import recovery as es
from .. import scoring, stats, units

LINKS = {"probit": (ndtri, ndtr), "logit": (logit, expit)}
SINGLE = ("leaky", "lower", "upper", "arith_mid", "mixture", "probit_mid", "logit_mid", "probit_mid_nc", "logit_mid_nc")
SCRAMBLE = 0.5


def _score_midpoint(score: np.ndarray, y: np.ndarray, trial: np.ndarray, flip: np.ndarray, dose: np.ndarray, q: float) -> float:
    signed = score.astype(np.float64) * (2.0 * y[trial] - 1.0)[None, :]
    runs = np.flatnonzero(np.isclose(dose, q))
    f = flip[runs][:, trial].astype(bool)
    n_conf = f.sum(axis=0)
    ok = n_conf > 0
    if not ok.any():
        return float("nan")
    u_conf = (signed[runs] * f).sum(axis=0)[ok] / n_conf[ok]
    return float(((signed[0][ok] + u_conf) > 0).mean())


def _pilot_recover(a_cong: float, a_conf: float, a0: float, n_cong: float, n_conf: float) -> dict:
    tau = a_cong - a_conf
    out = {"leaky": a0, "lower": a_conf, "upper": a_cong, "arith_mid": 0.5 * (a_cong + a_conf),
           "mixture": a_conf / (1.0 - tau) if tau < 1.0 else float("nan"), "tau": tau}
    for name, (z, zinv) in LINKS.items():
        zc, zf = float(z(scoring.clip(a_cong, n_cong))), float(z(scoring.clip(a_conf, n_conf)))
        zeta, beta = 0.5 * (zc + zf), 0.5 * (zc - zf)
        out[f"{name}_mid"] = float(zinv(zeta))
        out[f"{name}_mid_nc"] = float(zinv(float(z(scoring.clip(a0, n_conf))) - beta))
        out[f"{name}_beta"], out[f"{name}_zeta"] = beta, zeta
    return out


def _zshift(hi, lo, n) -> np.ndarray:
    z = LINKS["probit"][0]
    return np.array([float(z(scoring.clip(a, m))) - float(z(scoring.clip(b, m))) for a, b, m in zip(hi, lo, n)])


def _err_summary(v, ref) -> dict:
    v, ref = np.asarray(v, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    err = v - ref
    ok = np.isfinite(err)
    r = float(np.corrcoef(v[ok], ref[ok])[0, 1]) if ok.sum() > 2 and v[ok].std() > 0 and ref[ok].std() > 0 else float("nan")
    return {"error": stats.mean_ci(err), "mae": float(np.abs(err[ok]).mean()), "rmse": float(np.sqrt((err[ok] ** 2).mean())),
            "r_with_reference": r, "closer_than_leaky": None}


def _kendall(a, b) -> float:
    from scipy.stats import kendalltau

    r = kendalltau(a, b).statistic
    return float(r) if np.isfinite(r) else float("nan")


def _pair_agreement(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    i, j = np.triu_indices(a.size, 1)
    return float(np.mean(np.sign(a[i] - a[j]) == np.sign(b[i] - b[j])))


def participant(u: dict, *, include_full: bool = False) -> dict:
    y, dose, flip = u["y"].astype(np.int64), u["dose"], u["flip"].astype(bool)
    doses = sorted(float(q) for q in np.unique(dose) if q > 0)
    out = {}
    for key in [k for k in u if k.endswith("__pred")]:
        tag, d = key.split("__")[:2]
        trial = u[f"{tag}__trial"].astype(np.int64)
        sc = u.get(f"{tag}__{d}__score") if include_full else None
        s_all = scoring.unit_scores(u[key], y, trial) if include_full else None
        continuous = bool(sc is not None and np.unique(sc[0]).size > 2)
        for q in doses:
            c = es.unit_cell(u[key], y, trial, flip, dose, q)
            if include_full:
                runs = np.flatnonzero(np.isclose(dose, q))
                c = dict(c)
                c["a_all"] = float(s_all[runs].mean())
                c["n_trials"] = int(y.size)
                c["score_mid"] = _score_midpoint(sc, y, trial, flip, dose, q) if continuous else float("nan")
            out[tag, d, q] = c
    return out


def analyse(per: list[dict], ref_doses=(0.1, 0.2), *, include_full: bool = False) -> dict:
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
    ref_vals = [c["tau"]["mean"] for name, c in cells.items() if c["leak_free_by_design"] and float(name.rsplit("|", 1)[1]) in ref_doses]
    summary = {"reference_doses": list(ref_doses), "reference_cells": len(ref_vals),
               "reference_tau_negative": int(sum(v < 0 for v in ref_vals)),
               "reference_tau_min": float(min(ref_vals)) if ref_vals else float("nan"),
               "reference_tau_max": float(max(ref_vals)) if ref_vals else float("nan")}
    if not include_full:
        return {"n_participants": len(per), "doses": doses, "cells": cells, "reference_summary": summary,
                "not_ported": ["recovery", "recovery_multi_dose", "ranking", "beta_by_dose"]}

    n = len(per)
    small = [q for q in doses if q < SCRAMBLE]
    recovery_blk, multi_blk, ranking_blk, beta_blk = {}, {}, {}, {}
    est: dict = {}
    for tag, ref in ds.REFERENCE_OF.items():
        for d in sorted({kk[1] for kk in keys if kk[0] == tag}):
            if (ref, d, doses[0]) not in keys:
                continue
            ref0, leaky0 = col((ref, d, doses[0]), "a0"), col((tag, d, doses[0]), "a0")
            zb: dict = {}
            for q in doses:
                k = (tag, d, q)
                rec = [_pilot_recover(u[k]["a_cong"], u[k]["a_conf"], u[k]["a0"], u[k]["n_cong"] * u[k]["w"], u[k]["n_conf"] * u[k]["w"])
                       for u in per]
                ref_q = col((ref, d, q), "a_all")
                ac, af = col(k, "a_cong"), col(k, "a_conf")
                w = col(k, "w")
                cell = {
                    "leaky_a0": stats.mean_ci(leaky0), "reference_a0": stats.mean_ci(ref0), "reference_at_dose": stats.mean_ci(ref_q),
                    "inflation": stats.mean_ci(leaky0 - ref0),
                    "bracket_holds_vs_a0": int(((af <= ref0) & (ref0 <= ac)).sum()),
                    "bracket_holds_vs_dose": int(((af <= ref_q) & (ref_q <= ac)).sum()),
                    "lower_violations_vs_dose": int((af > ref_q).sum()), "upper_violations_vs_dose": int((ac < ref_q).sum()),
                    "saturated": int(((ac > 0.98) | (af < 0.02)).sum()),
                    "help": stats.mean_ci((ac - ref_q) / (1.0 - ref_q)), "harm": stats.mean_ci((ref_q - af) / ref_q),
                    "help_minus_harm": stats.mean_ci((ac - ref_q) / (1.0 - ref_q) - (ref_q - af) / ref_q),
                    "shift_help_probit": stats.mean_ci(_zshift(ac, ref_q, col(k, "n_cong") * w)),
                    "shift_harm_probit": stats.mean_ci(_zshift(ref_q, af, col(k, "n_conf") * w)),
                    "shift_harm_minus_help_probit": stats.mean_ci(_zshift(ref_q, af, col(k, "n_conf") * w)
                                                                  - _zshift(ac, ref_q, col(k, "n_cong") * w)),
                    "beta_probit": stats.mean_ci([r["probit_beta"] for r in rec]),
                    "beta_logit": stats.mean_ci([r["logit_beta"] for r in rec]),
                    "estimators": {}, "same_dose": {},
                }
                for u, r in zip(per, rec):
                    r["score_mid"] = u[k]["score_mid"]
                for e in SINGLE + ("score_mid",):
                    v = np.array([r[e] for r in rec], dtype=np.float64)
                    if not np.isfinite(v).any():
                        continue
                    cell["estimators"][e] = _err_summary(v, ref0)
                    est[tag, d, f"{e}@{q}"] = v
                for e in ("arith_mid", "mixture", "probit_mid", "logit_mid"):
                    cell["same_dose"][e] = _err_summary(np.array([r[e] for r in rec], dtype=np.float64), ref_q)
                zb[q] = {link: (np.array([r[f"{link}_zeta"] for r in rec]), np.array([r[f"{link}_beta"] for r in rec]))
                         for link in LINKS}
                recovery_blk[f"{tag}|{d}|{q}"] = cell
            multi = {}
            if small:
                for link, (z, zinv) in LINKS.items():
                    z0 = np.array([float(z(scoring.clip(p0, 400.0 * per[i][tag, d, doses[0]]["w"]))) for i, p0 in enumerate(leaky0)])
                    for name, qs in (("lin_all", small), ("lin_2", small[:2])):
                        if len(qs) < 2:
                            continue
                        zeta0 = np.array([float(np.polyfit(qs, [zb[q][link][0][i] for q in qs], 1)[1]) for i in range(n)])
                        beta0 = np.array([float(np.polyfit(qs, [zb[q][link][1][i] for q in qs], 1)[1]) for i in range(n)])
                        multi[f"{link}_zeta_{name}"] = zinv(zeta0)
                        multi[f"{link}_beta_{name}"] = zinv(z0 - beta0)
                    multi[f"{link}_beta_min"] = zinv(z0 - zb[small[0]][link][1])
                b0 = zb[small[0]]["probit"][1]
                beta_blk[f"{tag}|{d}"] = {
                    **{f"beta_probit@{q}": stats.mean_ci(zb[q]["probit"][1]) for q in doses},
                    **{f"delta_vs_{small[0]}@{q}": stats.mean_ci(zb[q]["probit"][1] - b0) for q in doses[1:]},
                    "implied_beta_at_0": stats.mean_ci([float(LINKS["probit"][0](scoring.clip(l0, 2000.0)))
                                                        - float(LINKS["probit"][0](scoring.clip(r0, 2000.0)))
                                                        for l0, r0 in zip(leaky0, ref0)]),
                }
            row = {"leaky": _err_summary(leaky0, ref0)}
            for e, v in multi.items():
                row[e] = _err_summary(v, ref0)
                est[tag, d, e] = v
            est[tag, d, "leaky"] = leaky0
            multi_blk[f"{tag}|{d}"] = row

    for tag, ref in ds.REFERENCE_OF.items():
        decs = sorted({kk[1] for kk in keys if kk[0] == tag and (ref, kk[1], doses[0]) in keys})
        if len(decs) < 3:
            continue
        ref_m = np.stack([col((ref, d, doses[0]), "a0") for d in decs])
        row = {"decoders": decs, "reference_cohort_mean": ref_m.mean(1).tolist()}
        names = sorted({kk[2] for kk in est if kk[0] == tag})
        for e in names:
            if any((tag, d, e) not in est for d in decs):
                continue
            v = np.stack([est[tag, d, e] for d in decs])
            per_k = [_kendall(v[:, i], ref_m[:, i]) for i in range(n)]
            row[e] = {
                "cohort_mean": np.nanmean(v, axis=1).tolist(),
                "kendall_cohort": _kendall(np.nanmean(v, axis=1), ref_m.mean(1)),
                "pair_agreement_cohort": _pair_agreement(np.nanmean(v, axis=1), ref_m.mean(1)),
                "kendall_per_participant": stats.mean_ci(per_k),
                "pair_agreement_per_participant": stats.mean_ci([_pair_agreement(v[:, i], ref_m[:, i]) for i in range(n)]),
            }
        ranking_blk[tag] = row

    return {"n_participants": n, "doses": doses, "schema": "committed_pilot_v2",
            "provenance_note": "Full exploratory blocks match the committed pilot-v2 script; the archived v1 partition aggregate "
                               "was written by an earlier uncommitted revision lacking shift_*_probit and score_mid keys.",
            "cells": cells, "recovery": recovery_blk, "recovery_multi_dose": multi_blk,
            "ranking": ranking_blk, "beta_by_dose": beta_blk, "reference_summary": summary, "not_ported": []}


def run(a) -> int:
    per = [participant(u, include_full=a.full) for _, u in es.iter_units(a.units, check="design")]
    if len(per) < 2:
        raise SystemExit("need at least two participants")
    out = analyse(per, tuple(float(x) for x in a.reference_doses.split(",")), include_full=a.full)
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
    p.add_argument("--full", action="store_true",
                   help="also emit uncited exploratory blocks (recovery, recovery_multi_dose, ranking, beta_by_dose)")
    p.add_argument("--out", required=True, help="output JSON")
    p.set_defaults(func=run)
