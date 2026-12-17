"""Matched-refit audit statistics: per-refit statistics, per-participant decisions at budget k, paired
contrasts (exact McNemar, Newcombe method-10 interval), guards and the mechanical classification of a contrast.

The paired interval defaults to Newcombe (1998) method 10. ``paired(..., method=8)`` reproduces the legacy
uncorrected interval and is labelled as such in its output.
"""

from __future__ import annotations

import numpy as np

from . import newcombe, scoring, stats

MARGIN = 0.10


# ----------------------------------------------------------------------------------------- per-run statistics
def rr_runs(S: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Per-run original-label ratio contrast; NaN for a run with an empty arm (kept in position)."""
    B = np.asarray(B, dtype=bool)
    out = np.full(S.shape[0], np.nan)
    for r in range(S.shape[0]):
        if B[r].any() and (~B[r]).any():
            out[r] = S[r][~B[r]].mean() - S[r][B[r]].mean()
    return out


def assigned_runs(S: np.ndarray, B: np.ndarray) -> np.ndarray:
    """2 (assigned-label accuracy - 1/2) per run (rho for IRL, pi for PERM)."""
    return scoring.rho_runs(scoring.assigned_from_original(S, B))


def htc_runs(S: np.ndarray, B: np.ndarray, q: float, c: np.ndarray) -> np.ndarray:
    return scoring.ht_runs(S, B, q, c)


# ------------------------------------------------------------------------------------------------ decisions
def decide(values: np.ndarray, k: int) -> dict:
    """Run-level decision on the first k runs (positions), NaN runs dropped and counted."""
    v = np.asarray(values, dtype=np.float64)[:k]
    avail = int(v.size)
    fin = v[np.isfinite(v)]
    p, status = stats.run_test(fin)
    det = bool(status == "ok" and p < 0.05)
    bound = det or bool(status != "ok" and fin.size >= 1 and np.all(fin > 0))
    return {"p": p, "status": status, "detect": det, "detect_bound": bound, "mean": float(fin.mean()) if fin.size else float("nan"),
            "runs_available": avail, "runs_dropped": int(avail - fin.size), "k": int(k)}


def cohort_detection(decs: list[dict]) -> dict:
    n = len(decs)
    k = sum(d["detect"] for d in decs)
    kb = sum(d["detect_bound"] for d in decs)
    lo, hi = stats.clopper_pearson(k, n)
    return {"n": n, "detected": int(k), "rate": k / n if n else float("nan"), "cp95": [lo, hi],
            "detected_bound": int(kb), "rate_bound": kb / n if n else float("nan"),
            "undefined": int(sum(d["status"] != "ok" for d in decs)),
            "undefined_zero_variance": int(sum(d["status"] == "zero_variance" for d in decs)),
            "runs_dropped_total": int(sum(d["runs_dropped"] for d in decs)),
            "short_prefix": int(sum(d["runs_available"] < d.get("k", d["runs_available"]) for d in decs))}


def cohort_null(decs: list[dict]) -> dict:
    """Cohort mean of the participant means of the per-run statistic, with a 95 % t interval and a one-sided test."""
    return stats.one_sided([d["mean"] for d in decs])


# ------------------------------------------------------------------------------------------------- contrasts
def paired(da: list[bool], db: list[bool], seed: int = 2104, method: int = 10) -> dict:
    da, db = np.asarray(da, dtype=bool), np.asarray(db, dtype=bool)
    a, b = int((da & db).sum()), int((da & ~db).sum())
    c, d = int((~da & db).sum()), int((~da & ~db).sum())
    nc = newcombe.interval(a, b, c, d, method=method)
    return {"n": int(da.size), "both": a, "A_only": b, "B_only": c, "neither": d,
            "p_A": float(da.mean()), "p_B": float(db.mean()), "diff": nc["diff"],
            "newcombe95": [nc["lo"], nc["hi"]], "newcombe_method": method, "newcombe_algorithm": nc["algorithm"], "bootstrap95": list(stats.bootstrap_paired_diff(da, db, seed=seed).values()),
            "mcnemar_p": stats.mcnemar_exact(b, c)}


def guard(decs: list[dict]) -> dict:
    """Guard on a reference cell (a route without the own-label path under test): false-rejection rate (CP 95 %) and the null-statistic mean (95 % t)."""
    det = cohort_detection(decs)
    nul = cohort_null(decs)
    failed = bool(det["cp95"][0] > 0.05 or not (nul["lo"] <= 0.0 <= nul["hi"]))
    return {"false_rejection": det, "null_mean": nul, "failed": failed,
            "reading": "guard failed" if failed else "not contradicted (precision: CP upper bound %.3f)" % det["cp95"][1]}


def classify(contrast: dict, holm_p: float, guard_a: dict, guard_b: dict) -> str:
    """Mechanical classification of one A - B contrast (Holm-adjusted p, guards, interval of the difference)."""
    if holm_p < 0.05:
        x_is_a = contrast["diff"] > 0
        g = guard_a if x_is_a else guard_b
        who = "A" if x_is_a else "B"
        if g is not None and g["failed"]:
            return f"{who} rejects more; {who}'s guard failed: not interpretable as sensitivity"
        return f"{who} detects more participants"
    lo, hi = contrast["newcombe95"]
    if lo >= -MARGIN and hi <= MARGIN:
        return "no material difference (+/-10 points)"
    return "unresolved at this budget"


def with_bound(decs: list[dict]) -> list[dict]:
    return [{**d, "detect": d["detect_bound"]} for d in decs]


def kappa(da, db) -> float:
    da, db = np.asarray(da, dtype=bool), np.asarray(db, dtype=bool)
    po = float((da == db).mean())
    pe = float(da.mean() * db.mean() + (1 - da.mean()) * (1 - db.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
