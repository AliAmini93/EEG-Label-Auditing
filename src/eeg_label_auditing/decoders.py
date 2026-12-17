"""Classical decoders on covariance windows, fitted once per label assignment on shared label-free preparations.

MDM, CSP+LDA, TS+LR, TS+SVM, TS+1NN and TS+MLP; supervised feature selection inside each
training fold (Sin) or once on all trials (Sout). Scores are oriented so that a positive score means class 1;
predictions are score > 0 (TS+1NN: the neighbour's label).
"""

from __future__ import annotations

import numpy as np

from . import spd

DECODERS = ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN")
OPTIONAL = ("TSMLP",)                               # gradient-trained network; slower, requested explicitly
MLP = {"hidden_layer_sizes": (128,), "alpha": 1e-4, "batch_size": 64, "learning_rate_init": 1e-3, "max_iter": 100,
       "tol": 0.0, "n_iter_no_change": 10_000, "random_state": 1804}


def _vec(logs: np.ndarray) -> np.ndarray:
    c = logs.shape[-1]
    iu = np.triu_indices(c)
    return logs[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))


def prepare(covs_tr: np.ndarray, covs_te: np.ndarray) -> dict:
    """Label-free preparation of one fold: whitening at the training Karcher mean, log maps, tangent vectors."""
    ref = spd.karcher_mean(covs_tr)
    w_tr, w_te = spd.whiten(covs_tr, ref), spd.whiten(covs_te, ref)
    l_tr, l_te = spd.logm(w_tr), spd.logm(w_te)
    x_tr, x_te = _vec(l_tr), _vec(l_te)
    d2 = (x_te ** 2).sum(1)[:, None] - 2.0 * x_te @ x_tr.T + (x_tr ** 2).sum(1)[None, :]
    return {"w_tr": w_tr, "w_te": w_te, "l_tr": l_tr, "x_tr": x_tr, "x_te": x_te, "nn": d2.argmin(axis=1),
            "c_tr": np.asarray(covs_tr, dtype=np.float64), "c_te": np.asarray(covs_te, dtype=np.float64)}


def _class_mean(prep: dict, mask: np.ndarray) -> np.ndarray:
    """Karcher mean of one class in whitened coordinates, started from the log-Euclidean mean."""
    m = spd.expm(prep["l_tr"][mask].mean(axis=0)[None])[0]
    covs = prep["w_tr"][mask]
    for _ in range(100):
        s, si = spd.sqrtm(m[None])[0], spd.invsqrtm(m[None])[0]
        t = spd.logm(si @ covs @ si).mean(axis=0)
        m = s @ spd.expm(t[None])[0] @ s
        m = 0.5 * (m + m.T)
        if np.linalg.norm(t) < 1e-9:
            break
    return m


def fit_predict(prep: dict, y_tr: np.ndarray, decoder: str) -> tuple[np.ndarray, np.ndarray]:
    """(prediction in {0,1}, score) on the fold's test windows for one assigned-label vector."""
    y_tr = np.asarray(y_tr).astype(np.int64)
    if decoder == "MDM":
        m0, m1 = _class_mean(prep, y_tr == 0), _class_mean(prep, y_tr == 1)
        score = spd.dist2_to(prep["w_te"], m0) - spd.dist2_to(prep["w_te"], m1)
    elif decoder == "CSPLDA":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        f = spd.csp_filters(prep["c_tr"][y_tr == 0].mean(axis=0), prep["c_tr"][y_tr == 1].mean(axis=0))
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(spd.csp_logvar(prep["c_tr"], f), y_tr)
        score = clf.decision_function(spd.csp_logvar(prep["c_te"], f))
    elif decoder == "TSLR":
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=1.0, max_iter=5000, tol=1e-8).fit(prep["x_tr"], y_tr)
        score = clf.decision_function(prep["x_te"])
    elif decoder == "TSSVM":
        from sklearn.svm import SVC

        clf = SVC(C=1.0, kernel="rbf", gamma="scale").fit(prep["x_tr"], y_tr)
        score = clf.decision_function(prep["x_te"])
    elif decoder == "TS1NN":
        score = 2.0 * y_tr[prep["nn"]] - 1.0
    elif decoder == "TSMLP":
        import warnings

        from sklearn.neural_network import MLPClassifier

        if "xs_tr" not in prep:                    # label-free standardisation, computed once per fold
            mu, sd = prep["x_tr"].mean(axis=0), prep["x_tr"].std(axis=0) + 1e-12
            prep["xs_tr"], prep["xs_te"] = (prep["x_tr"] - mu) / sd, (prep["x_te"] - mu) / sd
        from sklearn.exceptions import ConvergenceWarning

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)       # fixed 100 epochs by design; no convergence criterion
            clf = MLPClassifier(**MLP).fit(prep["xs_tr"], y_tr)
        pr = np.clip(clf.predict_proba(prep["xs_te"])[:, 1], 1e-12, 1 - 1e-12)
        score = np.log(pr) - np.log1p(-pr)
    else:
        raise ValueError(decoder)
    score = np.asarray(score, dtype=np.float64)
    return (score > 0).astype(np.int8), score.astype(np.float32)


def run_pipeline(covs_w: np.ndarray, fold: np.ndarray, labels_w: np.ndarray, decoders=DECODERS) -> dict:
    """Cross-validated predictions for every label run.

    covs_w (n_w, c, c); fold (n_w,); labels_w (n_runs, n_w) assigned labels of each window.
    Returns {decoder: (pred (n_runs, n_w) int8, score (n_runs, n_w) float32)}.
    """
    n_runs, n_w = labels_w.shape
    out = {d: (np.full((n_runs, n_w), -1, dtype=np.int8), np.zeros((n_runs, n_w), dtype=np.float32)) for d in decoders}
    for k in np.unique(fold):
        te, tr = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        prep = prepare(covs_w[tr], covs_w[te])
        for r in range(n_runs):
            for d in decoders:
                p, s = fit_predict(prep, labels_w[r, tr], d)
                out[d][0][r, te], out[d][1][r, te] = p, s
    return out


def run_selection(covs_w: np.ndarray, fold: np.ndarray, labels_w: np.ndarray, k_select: int) -> dict:
    """Supervised feature selection before TS+LR: inside each training fold (Sin) or once on all windows (Sout).

    The tangent reference is the label-free Karcher mean of all windows in both variants, so the only label
    pathway that differs is the selection step.
    """
    from sklearn.feature_selection import f_classif
    from sklearn.linear_model import LogisticRegression

    x = spd.tangent(covs_w, spd.karcher_mean(covs_w))
    n_runs, n_w = labels_w.shape
    out = {t: (np.full((n_runs, n_w), -1, dtype=np.int8), np.zeros((n_runs, n_w), dtype=np.float32)) for t in ("Sin", "Sout")}

    def top(xx, yy):
        return np.argsort(-f_classif(xx, yy)[0], kind="stable")[:k_select]

    for r in range(n_runs):
        y = labels_w[r].astype(np.int64)
        sel_all = top(x, y)
        for k in np.unique(fold):
            te, tr = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
            for tag, sel in (("Sin", top(x[tr], y[tr])), ("Sout", sel_all)):
                clf = LogisticRegression(C=1.0, max_iter=5000, tol=1e-8).fit(x[tr][:, sel], y[tr])
                s = clf.decision_function(x[te][:, sel])
                out[tag][0][r, te], out[tag][1][r, te] = (s > 0).astype(np.int8), s.astype(np.float32)
    return out
