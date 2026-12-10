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


def unit(covs_rows: np.ndarray, y: np.ndarray, wave: np.ndarray, pid: int) -> dict:
    """covs_rows (n_rows, c, c); y (n_rows,) in {0, 1}; wave (n_rows,) local waveform index 0..n_waveforms-1."""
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
