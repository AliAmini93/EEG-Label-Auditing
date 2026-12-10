"""Segment-level emotion-recognition protocol (DEAP): features, flips, folds and decoders.

Each 60-s trial is cut into 60 non-overlapping 1-s segments that inherit its label. DW: segments shuffled into 5
folds stratified by class (segment-level; a trial's segments sit in several folds); DG: all segments of a trial in
one fold. Band-power features from each segment's own 128 samples only (Hann periodogram, log mean power in 4-8,
8-14, 14-31, 31-45 Hz; 32 channels; 128 features), standardised within the training fold; RBF SVM, 5-NN, logistic
regression. Networks (EEGNet-8,2 / ShallowConvNet) take the raw segment, each channel standardised over the
participant's whole recording.
"""

from __future__ import annotations

import numpy as np

from . import designs as ds
from .data.deap import FS, N_EEG, N_SEG, SEG

BANDS = ((4.0, 8.0), (8.0, 14.0), (14.0, 31.0), (31.0, 45.0))
DECODERS = ("SVM", "KNN", "LR")
FLIP_STREAM, FOLD_STREAM, N_FOLDS = 1911, 1912, 5
DOSES = ((0.05, 30), (0.5, 2))
NET_DOSE, NET_REFITS, PAD_STREAM, NET_MAX_GROUP = 0.10, 12, 1953, 80


def features(x: np.ndarray) -> np.ndarray:
    """x (n_trials, 32, 7680) -> (n_trials, 60, 128) log band power, each segment from its own samples only."""
    seg = x.reshape(x.shape[0], N_EEG, N_SEG, SEG).transpose(0, 2, 1, 3)
    seg = seg - seg.mean(axis=-1, keepdims=True)
    psd = np.abs(np.fft.rfft(seg * np.hanning(SEG), axis=-1)) ** 2
    f = np.fft.rfftfreq(SEG, 1.0 / FS)
    out = [np.log(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20) for lo, hi in BANDS]
    return np.concatenate(out, axis=-1)


def label_runs(y: np.ndarray, pid: int) -> dict:
    flips, dose = [np.zeros(y.size, dtype=bool)], [0.0]
    for q, n in DOSES:
        rng = np.random.default_rng([FLIP_STREAM, int(pid), int(round(q * 100))])
        flips.extend(rng.random((n, y.size)) < q)
        dose.extend([q] * n)
    return {"flip": np.stack(flips), "dose": np.asarray(dose)}


def network_flips(y: np.ndarray, pid: int) -> dict:
    rng = np.random.default_rng([FLIP_STREAM, int(pid), int(round(NET_DOSE * 100))])
    flip = np.concatenate([np.zeros((1, y.size), dtype=bool), rng.random((NET_REFITS, y.size)) < NET_DOSE])
    return {"flip": flip, "dose": np.asarray([0.0] + [NET_DOSE] * NET_REFITS)}


def folds(y: np.ndarray, pid: int) -> dict:
    trial = np.repeat(np.arange(y.size), N_SEG)
    return {"DG": ds.stratified_folds(y, N_FOLDS, np.random.default_rng([FOLD_STREAM, pid, 0]))[trial],
            "DW": ds.stratified_folds(y[trial], N_FOLDS, np.random.default_rng([FOLD_STREAM, pid, 1]))}


def fit_predict(xtr, ytr, xte, decoder):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    if np.unique(ytr).size < 2:
        return np.full(xte.shape[0], int(ytr[0]), dtype=np.int8), np.zeros(xte.shape[0], dtype=np.float32)
    if decoder == "SVM":
        s = SVC(C=1.0, kernel="rbf", gamma="scale").fit(xtr, ytr).decision_function(xte)
    elif decoder == "LR":
        s = LogisticRegression(C=1.0, max_iter=2000).fit(xtr, ytr).decision_function(xte)
    else:
        s = KNeighborsClassifier(n_neighbors=5).fit(xtr, ytr).predict_proba(xte)[:, 1] - 0.5
    return (s > 0).astype(np.int8), np.asarray(s, dtype=np.float32)


def bandpower_unit(x: np.ndarray, y: np.ndarray, pid: int) -> dict:
    feat = features(x)
    n_t = y.size
    trial = np.repeat(np.arange(n_t), N_SEG)
    X = feat.reshape(n_t * N_SEG, -1)
    lr = label_runs(y, pid)
    labels = ds.assigned_labels(y, lr["flip"])[:, trial]
    save = {"y": y.astype(np.int8), "flip": lr["flip"], "dose": lr["dose"]}
    for tag, fold in folds(y, pid).items():
        save[f"{tag}__trial"], save[f"{tag}__fold"] = trial.astype(np.int16), fold.astype(np.int8)
        pred = {d: np.full(labels.shape, -1, dtype=np.int8) for d in DECODERS}
        score = {d: np.zeros(labels.shape, dtype=np.float32) for d in DECODERS}
        for k in range(N_FOLDS):
            te, tr = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
            mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-12
            xtr, xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            for r in range(labels.shape[0]):
                for d in DECODERS:
                    pred[d][r, te], score[d][r, te] = fit_predict(xtr, labels[r, tr], xte, d)
        for d in DECODERS:
            if (pred[d] < 0).any():
                raise FloatingPointError("unscored segment")
            save[f"{tag}__{d}__pred"], save[f"{tag}__{d}__score"] = pred[d], score[d]
    return save


def _pad(rows: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """rows padded to the given length with rows re-drawn from itself (the grouped trainer needs equal lengths)."""
    if rows.size >= length:
        return rows
    extra = rng.choice(rows, size=length - rows.size, replace=(length - rows.size) > rows.size)
    return np.concatenate([rows, extra])


def network_unit(x: np.ndarray, y: np.ndarray, pid: int, device, epochs: int = 100) -> dict:
    """Raw segments, per-channel standardisation over the whole recording; DG and DW; final-epoch predictions."""
    import torch

    from . import networks as deep

    x = (x - x.mean(axis=(0, 2), keepdims=True)) / (x.std(axis=(0, 2), keepdims=True) + 1e-12)
    seg = x.reshape(y.size, N_EEG, N_SEG, SEG).transpose(0, 2, 1, 3).reshape(y.size * N_SEG, N_EEG, SEG).astype(np.float32)
    trial = np.repeat(np.arange(y.size), N_SEG)
    X = torch.as_tensor(seg, device=device)
    fl = network_flips(y, pid)
    labels = ds.assigned_labels(y, fl["flip"])[:, trial].astype(np.int64)
    save = {"y": y.astype(np.int8), "flip": fl["flip"], "dose": fl["dose"]}
    for code, (tag, fold) in enumerate((("DG", folds(y, pid)["DG"]), ("DW", folds(y, pid)["DW"]))):
        jobs = [(k, r) for k in (int(v) for v in np.unique(fold)) for r in range(labels.shape[0])]
        save[f"{tag}__trial"], save[f"{tag}__fold"] = trial.astype(np.int16), fold.astype(np.int8)
        tr = {j: np.flatnonzero(fold != k) for j, (k, _) in enumerate(jobs)}
        te = {j: np.flatnonzero(fold == k) for j, (k, _) in enumerate(jobs)}
        n_tr, n_te = max(v.size for v in tr.values()), max(v.size for v in te.values())
        for name in ("EEGNet", "Shallow"):
            pred = np.full(labels.shape, -1, dtype=np.int8)
            for i in range(0, len(jobs), NET_MAX_GROUP):
                idx = list(range(i, min(i + NET_MAX_GROUP, len(jobs))))
                rng = np.random.default_rng([PAD_STREAM, int(pid), code, i])
                rows = np.stack([_pad(tr[j], n_tr, rng) for j in idx])
                tests = np.stack([_pad(te[j], n_te, rng) for j in idx])
                Y = torch.as_tensor(labels[[jobs[j][1] for j in idx]], device=device)
                out = deep.train_group_readouts(deep.MODELS[name], X, Y, rows, tests, 1805 + pid, device, epochs, (epochs,))
                for m, j in enumerate(idx):
                    pred[jobs[j][1], te[j]] = out["pred_ep"][-1, m, :te[j].size]
            if (pred < 0).any():
                raise FloatingPointError("unscored segment")
            save[f"{tag}__{name}__pred"] = pred
    return save
