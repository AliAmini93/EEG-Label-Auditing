"""Lee2019 / OpenBMI motor imagery (Lee et al. 2019, GigaDB doi:10.5524/100542, CC0): MAT reading and window store.

Expected input: a folder with sess01_subjNN_EEG_MI.mat and sess02_subjNN_EEG_MI.mat for NN = 01..54. Runs: 1 =
session-1 offline (EEG_MI_train), 2 = session-1 online (EEG_MI_test), 3/4 = session 2; 100 trials per run.
Windows: 20 sensorimotor channels, five 2-s windows starting 0-2 s after the cue at 1000 Hz, each filtered from its own
first sample; covariances 8-30 Hz + OAS; EEG 4-40 Hz, polyphase 1000 -> 128 Hz (16/125), 256 samples.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .. import windowing

FS, WLEN = 1000, 2000
OFFSETS = (0, 500, 1000, 1500, 2000)
CHANNELS = ("FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6")
PARTICIPANTS = tuple(range(1, 55))


def participant_part(mat_dir: str | Path, subj: int) -> dict:
    import scipy.io as sio

    meta, eeg, cov = [], [], []
    for sess in (1, 2):
        name = Path(mat_dir) / f"sess{sess:02d}_subj{subj:02d}_EEG_MI.mat"
        for part, run_off in (("EEG_MI_train", 0), ("EEG_MI_test", 1)):
            s = sio.loadmat(name, squeeze_me=True, struct_as_record=False, variable_names=[part])[part]
            chan = [str(c) for c in s.chan]
            if int(s.fs) != FS:
                raise ValueError("unexpected sampling rate")
            x = np.asarray(s.x, dtype=np.float64)[:, [chan.index(c) for c in CHANNELS]]
            onsets = np.asarray(s.t, dtype=np.int64).ravel()
            labels = np.asarray(s.y_dec, dtype=np.int64).ravel()
            if not (onsets.size == labels.size == 100 and set(labels.tolist()) == {1, 2}):
                raise ValueError("unexpected cue table")
            for pos, (t, lab) in enumerate(zip(onsets, labels)):
                segs = [x[t + off:t + off + WLEN].T for off in OFFSETS]
                if any(sg.shape != (len(CHANNELS), WLEN) for sg in segs):
                    raise ValueError("window outside the recording")
                cov.append(np.stack([windowing.oas(windowing.bandpass_window(sg, 8.0, 30.0, FS).T) for sg in segs]))
                eeg.append(np.stack([resample_poly(windowing.bandpass_window(sg, 4.0, 40.0, FS), 16, 125, axis=1)
                                     for sg in segs]).astype(np.float32))
                meta.append((subj, 2 * (sess - 1) + run_off + 1, pos, int(lab), int(t)))
    return {"meta": np.asarray(meta, dtype=np.int64), "eeg": np.stack(eeg), "covs": np.stack(cov)}
