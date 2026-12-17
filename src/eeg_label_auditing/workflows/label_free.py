"""Label-free exposure: a test-time step that reads test SIGNALS but never test LABELS (CPU; cohort-level output).

TS+LR on whole-trial covariances, trained on one session and tested on the other, both directions:
  plain      tangent space at the training session's Karcher mean (the test session is mapped with that mean);
  recentred  each session is whitened by its own Karcher mean; the test session's mean uses the test signals
             (never their labels).
Neither pipeline reads a test label, so no own-label audit can separate them. The command confirms this literally: it
re-runs both pipelines with --flips independently flipped test-label vectors (dose --dose, seeded stream
[1941, participant, training session]) and counts changed predictions (expected: 0).

Input store: meta.npz with participant (or subject), label in {1, 2} and session in {1, 2}, and covs.npy with one
covariance matrix per trial (row-aligned). The reported run used 4-s whole-trial covariances of Lee2019, which
`build-store --cohort lee2019 --recipe historical` writes to c3/ (not compared with the historical store on the real
files).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import runtime, spd, units
from ..data import stores

STREAM = 1941


def pipeline(c_tr, y_tr, c_te, y_te_given, recentre: bool) -> np.ndarray:
    """Predictions for the test session. y_te_given is accepted and, as in a correct pipeline, never used."""
    from sklearn.linear_model import LogisticRegression

    del y_te_given
    m_tr = spd.karcher_mean(c_tr)
    m_te = spd.karcher_mean(c_te) if recentre else m_tr
    x_tr = spd.tangent(spd.whiten(c_tr, m_tr), np.eye(c_tr.shape[-1]))
    x_te = spd.tangent(spd.whiten(c_te, m_te), np.eye(c_tr.shape[-1]))
    return LogisticRegression(C=1.0, max_iter=5000, tol=1e-8).fit(x_tr, y_tr).predict(x_te)


def _mean_ci(x) -> dict:
    """Cohort mean with a 95 % t interval (operation order of the original label-free analysis)."""
    from scipy import stats

    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return {"n": int(n), "mean": float(x.mean()) if n else float("nan"), "lo": float("nan"), "hi": float("nan")}
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return {"n": int(n), "mean": float(m), "lo": float(m - h), "hi": float(m + h), "sd": float(x.std(ddof=1))}


def analyse(meta, covs, flips: int = 20, dose: float = 0.05) -> dict:
    runtime.quiet_known_warnings()
    idf = stores.id_field(meta)
    plain, rec, changed, n_pred = [], [], 0, 0
    for pid in np.unique(meta[idf]):
        rows = np.flatnonzero(meta[idf] == pid)
        y, sess = (meta["label"][rows] - 1).astype(np.int64), meta["session"][rows]
        c = np.asarray(covs[rows], dtype=np.float64)
        acc = {False: [], True: []}
        for s_tr in (1, 2):
            tr, te = sess == s_tr, sess != s_tr
            rng = np.random.default_rng([STREAM, int(pid), s_tr])
            for flag in (False, True):
                p0 = pipeline(c[tr], y[tr], c[te], y[te], flag)
                acc[flag].append(float((p0 == y[te]).mean()))
                for _ in range(flips):
                    y_given = np.where(rng.random(te.sum()) < dose, 1 - y[te], y[te])
                    changed += int((pipeline(c[tr], y[tr], c[te], y_given, flag) != p0).sum())
                    n_pred += int(te.sum())
        plain.append(np.mean(acc[False]))
        rec.append(np.mean(acc[True]))
    plain, rec = np.array(plain), np.array(rec)
    return {"n_participants": int(plain.size), "decoder": "TSLR",
            "design": "train one session, test the other; both directions averaged",
            "accuracy_plain": _mean_ci(plain), "accuracy_recentred_with_test_signals": _mean_ci(rec),
            "difference_recentred_minus_plain": _mean_ci(rec - plain), "participants_with_positive_difference": int((rec > plain).sum()),
            "predictions_recomputed_under_flipped_test_labels": n_pred, "predictions_changed_by_flipping_test_labels": changed,
            "own_label_effect": "exactly zero by construction in both pipelines (no test label is read)"}


def add_parser(sub) -> None:
    p = sub.add_parser("label-free", help="label-free exposure (test signals, never test labels): accuracy gain and "
                       "literal check that flipped test labels change no prediction (CPU)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True, help="folder with meta.npz (participant, label, session) and covs.npy")
    p.add_argument("--flips", type=int, default=20)
    p.add_argument("--dose", type=float, default=0.05)
    p.add_argument("--cohort", default=None, help="cohort label written first in the output (the historical aggregate has "
                   "cohort = lee2019); omitted: no cohort key")
    p.add_argument("--out", required=True, help="output JSON (cohort aggregates)")
    p.set_defaults(func=run)


def run(a) -> int:
    store = Path(a.store)
    meta = np.load(store / stores.META, allow_pickle=False)
    covs = np.load(store / stores.COVS, mmap_mode="r")
    res = analyse(meta, covs, a.flips, a.dose)
    if a.cohort:
        res = {"cohort": a.cohort, **res}
    units.atomic_json(a.out, res)
    d = res["difference_recentred_minus_plain"]
    print(f"recentred - plain: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]; predictions changed by flipped test "
          f"labels: {res['predictions_changed_by_flipping_test_labels']} of {res['predictions_recomputed_under_flipped_test_labels']}")
    return 0
