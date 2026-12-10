"""Cohort- and refit-level statistics (scipy distributions only).

Output dictionaries use the layout {n, mean, lo, hi, sd} (+ one-sided t fields) that the aggregate files and the
table generators expect. Paired-proportion intervals live in :mod:`eeg_label_auditing.newcombe`.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as st


def mean_ci(x) -> dict:
    """Mean with a 95 % t interval over the finite values (participants are the unit)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return {"n": int(n), "mean": float(x.mean()) if n else float("nan"), "lo": float("nan"), "hi": float("nan")}
    m, sd = x.mean(), x.std(ddof=1)
    h = st.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return {"n": int(n), "mean": float(m), "lo": float(m - h), "hi": float(m + h), "sd": float(sd)}


def one_sided(x, with_t: bool = True, with_less: bool = False) -> dict:
    """mean_ci plus the one-sided one-sample t test of mean > 0 (scipy's test on all values; NaN propagates)."""
    x = np.asarray(x, dtype=np.float64)
    r = st.ttest_1samp(x, 0.0, alternative="greater")
    out = {**mean_ci(x)}
    if with_t:
        out["t"] = float(r.statistic)
    out["p_greater"] = float(r.pvalue)
    if with_less:
        out["p_less"] = float(st.ttest_1samp(x, 0.0, alternative="less").pvalue)
    out["n_positive"] = int((x > 0).sum())
    return out


def holm(ps: dict) -> dict:
    """Holm step-down adjusted p values (input order breaks ties)."""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, run, m = {}, 0.0, len(items)
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def inside(ci: dict, margin: float) -> bool:
    return bool(ci["lo"] >= -margin and ci["hi"] <= margin)


def run_test(values, zero_tol: float = 1e-12) -> tuple[float, str]:
    """One-sided t test of mean > 0 over per-refit values (approximate; df = number of finite values - 1).

    Returns (p, status) with status 'ok', 'zero_variance' or 'too_few'; p is NaN unless status is 'ok'. A standard
    deviation <= zero_tol x max(1, |mean|) counts as zero (floating-point residue of equal values). zero_tol = 0
    reproduces the rule of the recovery analyses (any positive spread is enough)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), "too_few"
    sd = v.std(ddof=1)
    if not sd > zero_tol * max(1.0, abs(float(v.mean()))):
        return float("nan"), "zero_variance"
    t = v.mean() / (sd / np.sqrt(v.size))
    return float(st.t.sf(t, v.size - 1)), "ok"


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    a = 1.0 - level
    lo = 0.0 if k == 0 else float(st.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(st.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * st.binom.cdf(min(b, c), n, 0.5)))


def bootstrap_paired_diff(da, db, n_boot: int = 10_000, seed: int = 2104) -> dict:
    """Participant-bootstrap percentile interval of mean(da) - mean(db) (da, db in {0, 1}, paired). Descriptive."""
    da, db = np.asarray(da, dtype=np.float64), np.asarray(db, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, da.size, size=(n_boot, da.size))
    d = da[idx].mean(axis=1) - db[idx].mean(axis=1)
    return {"lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def kappa(da, db) -> float:
    """Cohen's kappa of two binary decision vectors; NaN (undefined, 0/0) when chance agreement is 1."""
    da, db = np.asarray(da, dtype=bool), np.asarray(db, dtype=bool)
    po = float((da == db).mean())
    pe = float(da.mean() * db.mean() + (1 - da.mean()) * (1 - db.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
