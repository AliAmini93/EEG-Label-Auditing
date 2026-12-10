"""External-recipe adapter: the MNE-Python v1.11.0 example `decoding_csp_eeg.py` applied to one Dreyer2023 participant.

Lnn comments refer to lines of that example at MNE-Python v1.11.0 (BSD-3-Clause; not included here, see
NOTICE.md). The example itself is never executed; this module re-states its steps with the
adaptations marked 'adapted' (GDF loader, channel types, event names, binary labels) and adds an injected positive
control (five shifted crops per epoch).
"""

from __future__ import annotations

import numpy as np

TMIN, TMAX = -1.0, 4.0                                  # L44
CROP = (1.0, 2.0)                                       # L73
SPLITS, TEST_SIZE, SEED = 10, 0.2, 42                   # L83
INJECT_STARTS = (0.5, 0.75, 1.0, 1.25, 1.5)             # injected positive control (ours)
EVENT_NAMES = {"769": "left_hand", "770": "right_hand"}


def make_pipeline():
    """L87-91: CSP(4, reg=None, log=True, norm_trace=False) -> LDA, as one scikit-learn Pipeline."""
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline

    return Pipeline([("CSP", CSP(n_components=4, reg=None, log=True, norm_trace=False)), ("LDA", LinearDiscriminantAnalysis())])


def set_types(raw) -> dict:
    """Adapter: EOG1-3 -> eog, EMG* -> emg (the GDF reader types all channels as EEG)."""
    mapping = {c: ("eog" if c.upper().startswith("EOG") else "emg") for c in raw.ch_names if c.upper().startswith(("EOG", "EMG"))}
    raw.set_channel_types(mapping, verbose="ERROR")
    return mapping


def prepare(run_paths: list) -> dict:
    """Label-free part of the recipe (L48-82), computed once per participant."""
    import mne
    from mne import Epochs, pick_types
    from mne.channels import make_standard_montage
    from mne.io import concatenate_raws

    raws = []
    for p in run_paths:                                                          # L48-49 (adapted loader)
        r = mne.io.read_raw_gdf(p, preload=True, verbose="ERROR")
        set_types(r)                                                             # L50 (adapted)
        raws.append(r)
    raw = concatenate_raws(raws, verbose="ERROR")
    raw.set_montage(make_standard_montage("standard_1005"), verbose="ERROR")     # L51-52
    raw.annotations.rename(EVENT_NAMES, verbose="ERROR")                         # L53 (adapted mapping)
    raw.set_eeg_reference(projection=True, verbose="ERROR")                      # L54
    raw.filter(7.0, 30.0, fir_design="firwin", skip_by_annotation="edge", verbose="ERROR")  # L57
    picks = pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False, exclude="bads")  # L59
    epochs = Epochs(raw, event_id=["left_hand", "right_hand"], tmin=TMIN, tmax=TMAX, proj=True, picks=picks,
                    baseline=None, preload=True, verbose="ERROR")               # L63-72
    epochs_train = epochs.copy().crop(tmin=CROP[0], tmax=CROP[1])               # L73
    labels = (epochs.events[:, -1] == epochs.event_id["right_hand"]).astype(int)  # L74 (adapted)
    data = epochs.get_data(copy=False)                                           # L81
    train = epochs_train.get_data(copy=False)                                    # L82
    sfreq = float(epochs.info["sfreq"])
    n = train.shape[2]
    starts = [int(round((s - TMIN) * sfreq)) for s in INJECT_STARTS]
    crops = np.stack([data[:, :, s:s + n] for s in starts], axis=1)             # (epochs, 5, ch, n)
    return {"X": train, "y": labels, "crops": crops.reshape(-1, crops.shape[2], n), "crop_trial": np.repeat(np.arange(train.shape[0]), len(starts)),
            "n_eeg": len(picks), "sfreq": sfreq, "n_samples": n, "n_epochs": train.shape[0],
            "drop_log_nonempty": int(sum(1 for d in epochs.drop_log if d)), "event_samples": epochs.events[:, 0].copy(),
            "filter_length_s": None}


def splits(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import ShuffleSplit

    return list(ShuffleSplit(SPLITS, test_size=TEST_SIZE, random_state=SEED).split(np.zeros((n, 1))))


def fit_predict(X: np.ndarray, labels: np.ndarray, sp: list) -> tuple[np.ndarray, np.ndarray]:
    """(splits, n_test) predictions of a clone of the pipeline fitted on each split's training items (L92 internals),
    and (splits,) failure flags. A fit that raises (as CSP's generalized eigendecomposition can on
    rank-deficient data) gives no prediction for that split (-1), which is what cross_val_score's default
    error_score=nan does to the split's score."""
    from sklearn.base import clone

    base = make_pipeline()
    out, fail = [], []
    for tr, te in sp:
        try:
            est = clone(base).fit(X[tr], labels[tr])
            out.append(est.predict(X[te]).astype(np.int8))
            fail.append(False)
        except (np.linalg.LinAlgError, ValueError):
            out.append(np.full(te.size, -1, dtype=np.int8))
            fail.append(True)
    return np.stack(out), np.asarray(fail)


def cross_val_reference(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """L83 + L92 exactly as written in the example (used once per participant to check the adapter's equivalence)."""
    from sklearn.model_selection import ShuffleSplit, cross_val_score

    cv = ShuffleSplit(SPLITS, test_size=TEST_SIZE, random_state=SEED)
    return cross_val_score(make_pipeline(), X, labels, cv=cv, n_jobs=None)
