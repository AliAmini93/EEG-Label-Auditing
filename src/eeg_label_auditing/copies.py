"""Natural exact copies (HS-Stroke): the own-label refits flipped by row and by waveform.

Input: a covariance store whose rows carry a waveform index (rows with byte-identical signals share it). Pipelines,
within participant, 5 folds stratified by class, fixed across refits: HR folds drawn over rows (copies of a scored row
can sit in the training folds), HG folds drawn over distinct waveforms (all copies in one fold). Flip units
(independent Bernoulli flips, 0.05 x 20 and 0.5 x 2): 'row' (each row on its own) and 'waveform' (all copies of a
waveform together). Decoders TS+LR and TS+SVM on 8-30 Hz covariances.
"""

from __future__ import annotations

import numpy as np

from . import decoders as dec
from . import designs as ds

DECODERS = ("TSLR", "TSSVM")
FLIP_STREAM, FOLD_STREAM, N_FOLDS = 1921, 1922, 5
DOSES = ((0.05, 20), (0.5, 2))


def flips(n_units: int, pid: int, unit_code: int) -> dict:
    out, dose = [np.zeros(n_units, dtype=bool)], [0.0]
    for q, n in DOSES:
        rng = np.random.default_rng([FLIP_STREAM, int(pid), unit_code, int(round(q * 100))])
        out.extend(rng.random((n, n_units)) < q)
        dose.extend([q] * n)
    return {"flip": np.stack(out), "dose": np.asarray(dose)}


def validate(covs_rows: np.ndarray, y: np.ndarray, wave: np.ndarray) -> None:
    """Input checks (no effect on any computed value): one square finite covariance per row, binary labels, waveform
    indices 0..W-1 with every index used, and one label per waveform. Raise ValueError / RuntimeError otherwise."""
    covs_rows, y, wave = np.asarray(covs_rows), np.asarray(y), np.asarray(wave)
    if covs_rows.ndim != 3 or covs_rows.shape[1] != covs_rows.shape[2]:
        raise ValueError(f"covariances must have shape (rows, c, c), got {covs_rows.shape}")
    if not (covs_rows.shape[0] == y.size == wave.size) or y.ndim != 1 or wave.ndim != 1:
        raise ValueError("covariances, labels and waveform indices must have one entry per row")
    if not np.isfinite(covs_rows).all():
        raise ValueError("non-finite covariance")
    if not set(np.unique(y).tolist()) <= {0, 1}:
        raise ValueError("labels must be in {0, 1}")
    if wave.dtype.kind not in "iu" or wave.size == 0 or wave.min() != 0:
        raise ValueError("waveform indices must be integers starting at 0")
    if np.bincount(wave).min() == 0:
        raise ValueError("waveform indices must be contiguous (every index 0..W-1 used)")
    y_wave = np.full(int(wave.max()) + 1, -1)
    y_wave[wave] = y
    if not np.array_equal(y_wave[wave], y):
        raise RuntimeError("copies of one waveform carry different labels")


def unit(covs_rows: np.ndarray, y: np.ndarray, wave: np.ndarray, pid: int) -> dict:
    """covs_rows (n_rows, c, c); y (n_rows,) in {0, 1}; wave (n_rows,) local waveform index 0..n_waveforms-1."""
    validate(covs_rows, y, wave)
    n_w = int(wave.max()) + 1
    y_wave = np.zeros(n_w, dtype=np.int64)
    y_wave[wave] = y
    if not np.array_equal(y_wave[wave], y):
        raise RuntimeError("copies of one waveform carry different labels")
    fold = {"HR": ds.stratified_folds(y, N_FOLDS, np.random.default_rng([FOLD_STREAM, pid, 0])),
            "HG": ds.stratified_folds(y_wave, N_FOLDS, np.random.default_rng([FOLD_STREAM, pid, 1]))[wave]}
    fr, fw = flips(y.size, pid, 0), flips(n_w, pid, 1)
    flip_rows = {"row": fr["flip"], "waveform": fw["flip"][:, wave]}
    save = {"y": y.astype(np.int8), "dose": fr["dose"], "wave": wave.astype(np.int32),
            "copies_of_row": np.bincount(wave)[wave].astype(np.int16)}
    for tag in ("HR", "HG"):
        save[f"{tag}__fold"] = fold[tag].astype(np.int8)
        for u, f in flip_rows.items():
            labels = np.where(f, 1 - y[None, :], y[None, :]).astype(np.int8)
            save[f"flip__{u}"] = f
            for d, (pred, _) in dec.run_pipeline(covs_rows, fold[tag], labels, DECODERS).items():
                if (pred < 0).any():
                    raise FloatingPointError("unscored row")
                save[f"{tag}__{u}__{d}__pred"] = pred
    return save
