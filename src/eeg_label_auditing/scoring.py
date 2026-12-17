"""Unit scores, own-label contrasts (R, RR, HT, HTc), assigned-label statistics and the recovery formulas.

Written from the definitions of the audit statistics given in the accompanying manuscript.

Conventions: S (refits, units) is the mean correctness of each unit's scored rows against the ORIGINAL label; B
(refits, units) is True where the unit's assigned label differs from the original; refit 0 is the unperturbed
pipeline.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit, ndtr, ndtri

from . import stats


# ------------------------------------------------------------------------------------------------- unit scores
def unit_scores(pred: np.ndarray, label_unit: np.ndarray, unit_of_row: np.ndarray) -> np.ndarray:
    """(runs, units) mean correctness of each unit's rows. label_unit is (units,) or (runs, units)."""
    pred = np.asarray(pred).astype(np.int64)
    unit_of_row = np.asarray(unit_of_row).astype(np.int64)
    lab = np.asarray(label_unit).astype(np.int64)
    n_u = lab.shape[-1]
    lab_rows = lab[..., unit_of_row]
    if lab_rows.ndim == 1:
        lab_rows = np.broadcast_to(lab_rows, pred.shape)
    ok = (pred == lab_rows).astype(np.float64)
    cnt = np.bincount(unit_of_row, minlength=n_u).astype(np.float64)
    out = np.empty((pred.shape[0], n_u))
    for r in range(pred.shape[0]):
        out[r] = np.bincount(unit_of_row, weights=ok[r], minlength=n_u) / cnt
    return out


def assigned_from_original(S: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Assigned-label unit score for binary predictions: S(1 - B) + (1 - S)B."""
    B = np.asarray(B, dtype=bool)
    return np.where(B, 1.0 - S, S)


# ----------------------------------------------------------------------------------------- own-label contrasts
def pooled(S: np.ndarray, B: np.ndarray) -> dict:
    """Pooled ratio (Hajek) contrast over (refit, unit) cells (the recovery analyses' tau-hat)."""
    B = np.asarray(B, dtype=bool)
    a_conf = float(S[B].mean()) if B.any() else float("nan")
    a_cong = float(S[~B].mean()) if (~B).any() else float("nan")
    return {"a_cong": a_cong, "a_conf": a_conf, "tau": a_cong - a_conf, "n_cong": int((~B).sum()), "n_conf": int(B.sum())}


def per_run_rr(S: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, int]:
    """Per-run ratio contrasts over runs whose two arms are non-empty; also the number of runs dropped."""
    B = np.asarray(B, dtype=bool)
    keep = [r for r in range(S.shape[0]) if B[r].any() and (~B[r]).any()]
    v = np.array([S[r][~B[r]].mean() - S[r][B[r]].mean() for r in keep], dtype=np.float64)
    return v, int(S.shape[0] - len(keep))


def historical_p_run(rr: np.ndarray) -> float:
    """Run-level p value of the recovery analyses: one-sided t over per-refit contrasts; NaN unless >1 value and positive spread."""
    p, status = stats.run_test(rr, zero_tol=0.0) if rr.size > 1 else (float("nan"), "too_few")
    return p


def ht_runs(S: np.ndarray, B: np.ndarray, q: float, c: np.ndarray | None = None) -> np.ndarray:
    """Per-run HT (c None) or HTc (c = fixed unit baseline) values: mean over units of (S - c) w."""
    B = np.asarray(B, dtype=bool)
    w = np.where(B, -1.0 / q, 1.0 / (1.0 - q))
    x = S if c is None else S - np.asarray(c)[None, :]
    return (x * w).mean(axis=1)


def centred_arm_means(S: np.ndarray, B: np.ndarray, q: float, c: np.ndarray) -> tuple[float, float]:
    """Centred-HT estimates of mu0 = mean_i E[S_i | B_i = 0] and mu1 = mean_i E[S_i | B_i = 1]."""
    B = np.asarray(B, dtype=bool)
    x = S - np.asarray(c)[None, :]
    cbar = float(np.mean(c))
    mu0 = cbar + float((x * (~B) / (1.0 - q)).mean())
    mu1 = cbar + float((x * B / q).mean())
    return mu0, mu1


def rho_runs(A_assigned: np.ndarray) -> np.ndarray:
    """Assigned-label statistic per run: 2 (mean over units of the assigned-label score - 1/2)."""
    return 2.0 * (A_assigned.mean(axis=1) - 0.5)


# ------------------------------------------------------------------------------------------ recovery formulas
def clip(p: float, n: float) -> float:
    return float(min(max(p, 0.5 / n), 1.0 - 0.5 / n))


def lg(p: float, n: float) -> float:
    return float(logit(clip(p, n)))


def recovery(a_cong: float, a_conf: float, a0: float, n_cong_rows: float, n_conf_rows: float, a0_rows: float | None = None) -> dict:
    """E*, MIX, MID, L0, U0 and the identity-dominance flag from one leaky cell (n in rows). A0 is clipped with the
    flipped-arm count (historical) unless a0_rows is given (sensitivity RA-4: rows of the unmodified refit)."""
    beta = 0.5 * (lg(a_cong, n_cong_rows) - lg(a_conf, n_conf_rows))
    tau = a_cong - a_conf
    ok = tau < 1.0
    return {"E_star": float(expit(lg(a0, n_conf_rows if a0_rows is None else a0_rows) - beta)),
            "MIX": a_conf / (1.0 - tau) if ok else float("nan"),
            "MID": 0.5 * (a_cong + a_conf),
            "L0": a0 - 0.5 * tau, "U0": (a0 - tau) / (1.0 - tau) if ok else float("nan"),
            "dominated": bool(tau > 0.60 or a_cong > 0.98 or a_conf < 0.02), "beta_logit": beta}


def probit_mid_nc(a_cong: float, a_conf: float, a0: float, n_cong_rows: float, n_conf_rows: float) -> float:
    """Probit version of E*: Phi(z(A0) - beta_probit), all proportions clipped as in E* (secondary estimator)."""
    beta = 0.5 * (float(ndtri(clip(a_cong, n_cong_rows))) - float(ndtri(clip(a_conf, n_conf_rows))))
    return float(ndtr(float(ndtri(clip(a0, n_conf_rows))) - beta))


def score_midpoint(score: np.ndarray, y_unit: np.ndarray, unit_of_row: np.ndarray, B_unit: np.ndarray,
                   runs: np.ndarray) -> float:
    """Per-window evidence midpoint (secondary estimator): accuracy of sign(u0 + mean conflict-run signed score) over windows whose
    unit was flipped in at least one of the given runs."""
    signed = np.asarray(score, dtype=np.float64) * (2.0 * np.asarray(y_unit)[unit_of_row] - 1.0)[None, :]
    f = np.asarray(B_unit, dtype=bool)[runs][:, unit_of_row]
    n_conf = f.sum(axis=0)
    ok = n_conf > 0
    if not ok.any():
        return float("nan")
    u_conf = (signed[runs] * f).sum(axis=0)[ok] / n_conf[ok]
    return float(((signed[0][ok] + u_conf) > 0).mean())


# --------------------------------------------------------------------------------- one participant, one cell
def cell(S: np.ndarray, B: np.ndarray, dose: np.ndarray, q: float, rows_per_unit: float) -> dict:
    """Per-participant cell at dose q: pooled ratio contrast, per-refit RR/HT/HTc and centred arm means. S, B include refit 0 (row 0)."""
    runs = np.flatnonzero(np.isclose(dose, q))
    s, f = S[runs], np.asarray(B, dtype=bool)[runs]
    c = pooled(s, f)
    rr, dropped = per_run_rr(s, f)
    c0 = S[0]
    ht_r, htc_r = ht_runs(s, f, q), ht_runs(s, f, q, c0)
    mu0, mu1 = centred_arm_means(s, f, q, c0)
    c.update({"p_run": historical_p_run(rr), "n_runs": int(runs.size), "a0": float(S[0].mean()), "a_all": float(s.mean()),
              "w": float(rows_per_unit), "se_tau": float(rr.std(ddof=1) / np.sqrt(rr.size)) if rr.size > 1 else float("nan"),
              "RR": float(rr.mean()) if rr.size else float("nan"), "rr_runs": rr, "runs_dropped_empty_arm": dropped,
              "HT": float(ht_r.mean()), "HTc": float(htc_r.mean()), "ht_runs": ht_r, "htc_runs": htc_r,
              "p_run_htc": stats.run_test(htc_r, zero_tol=0.0)[0], "p_run_ht": stats.run_test(ht_r, zero_tol=0.0)[0],
              "mu0_c": mu0, "mu1_c": mu1})
    return c
