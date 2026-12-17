"""Lee2019 / OpenBMI: the historical stores of the earlier analyses (`build-store --cohort lee2019 --recipe historical`).

Two stores from the same MAT files and cue tables as `lee2019.py`:

c3/  whole-trial 4-s windows with trial-local filtering: the window [cue - 3 s, cue + 4 s) at 1000 Hz is filtered
     (4th-order causal Butterworth, steady-state initial conditions scaled by the first sample) and cropped to
     [cue, cue + 4 s): 8-30 Hz OAS covariance (covs.npy, n x 20 x 20) and 4-40 Hz EEG, polyphase 1000 -> 128 Hz (16/125),
     last 512 samples (eeg.npy, float32). This is the store of the label-free case (`label-free`).
c4/  six 2-s windows, each filtered from its own first sample: V0.0 [0, 2), V0.5 [0.5, 2.5), V1.0 [1, 3), V1.5 [1.5, 3.5),
     V2.0 [2, 4) and the pre-cue window P [-2.5, -0.5) s (index 5); covariances (n x 6 x 20 x 20) and EEG (n x 6 x 20 x 256).
     The 2-s analyses read windows [:, :5]; P is kept for the layout of the historical store.

meta.npz (both): subject, session (1, 2), run (0-3: 2 (session - 1) + 0 offline / 1 online), pos, label (1, 2), onset,
columns. The OAS shrinkage adds the diagonal floor after the shrunk matrix, in the historical order ((1 - s) S + s mu I,
then + floor I); `lee2019.py` adds both in one step, which can differ in the last bit.

Ported from the historical builder (see PROVENANCE.md); omitted: the host-memory guard, the raw-file SHA-256 and the
duplicate-window audit (they need identifying hashes). Parity with the historical stores has not been checked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

from .lee2019 import CHANNELS, PARTICIPANTS  # noqa: F401  (re-exported for the builder)

FS, LEAD, MI, WLEN = 1000, 3000, 4000, 2000
WINDOWS = (("V0.0", 0), ("V0.5", 500), ("V1.0", 1000), ("V1.5", 1500), ("V2.0", 2000), ("P", -2500))
META_FIELDS = ("subject", "session", "run", "pos", "label", "onset")


def causal_bandpass(x_ch_by_t: np.ndarray, lo: float, hi: float, fs: float, order: int = 4) -> np.ndarray:
    """Causal Butterworth band-pass per channel with steady-state initial conditions (historical helper, verbatim)."""
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    x = x_ch_by_t.T  # samples x channels
    zi = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
    y, _ = sosfilt(sos, x, axis=0, zi=zi)
    return y.T


def oas_cov(seg_t_by_ch: np.ndarray) -> np.ndarray:
    """OAS-shrunk covariance with the diagonal floor added last (historical helper, verbatim)."""
    x = seg_t_by_ch - seg_t_by_ch.mean(0, keepdims=True)
    n, p = x.shape
    s = x.T @ x / n
    mu = np.trace(s) / p
    alpha = np.mean(s ** 2)
    num = alpha + mu ** 2
    den = (n + 1.0) * (alpha - mu ** 2 / p)
    shrink = 1.0 if den == 0 else min(num / den, 1.0)
    c = (1.0 - shrink) * s + shrink * mu * np.eye(p)
    floor = max(1e-10 * mu, 1e-12)
    return c + floor * np.eye(p)


def trial_features(x: np.ndarray, t: int) -> tuple:
    """(4-s covariance, 4-s EEG, six window covariances, six window EEG) of the cue at sample t; x (samples, channels)."""
    w = x[t - LEAD:t + MI].T
    if w.shape != (len(CHANNELS), LEAD + MI):
        raise ValueError("4-s window with its filter lead lies outside the recording")
    cov = oas_cov(causal_bandpass(w, 8.0, 30.0, FS)[:, LEAD:].T)
    eeg = resample_poly(causal_bandpass(w, 4.0, 40.0, FS), 16, 125, axis=1)[:, -512:].astype(np.float32)
    wc, we = [], []
    for _, off in WINDOWS:
        seg = x[t + off:t + off + WLEN].T
        if seg.shape != (len(CHANNELS), WLEN):
            raise ValueError("2-s window outside the recording")
        wc.append(oas_cov(causal_bandpass(seg, 8.0, 30.0, FS).T))
        we.append(resample_poly(causal_bandpass(seg, 4.0, 40.0, FS), 16, 125, axis=1).astype(np.float32))
    return cov, eeg, np.stack(wc), np.stack(we)


def participant_part(mat_dir: str | Path, subj: int) -> dict:
    import scipy.io as sio

    covs, eeg, wcov, weeg, meta = [], [], [], [], []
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
            del s
            if not (onsets.size == labels.size == 100 and set(labels.tolist()) == {1, 2}):
                raise ValueError("unexpected cue table")
            for pos, (t, lab) in enumerate(zip(onsets, labels)):
                c, e, wc, we = trial_features(x, int(t))
                covs.append(c)
                eeg.append(e)
                wcov.append(wc)
                weeg.append(we)
                meta.append((subj, sess, 2 * (sess - 1) + run_off, pos, int(lab), int(t)))
    return {"meta": np.asarray(meta, dtype=np.int64), "covs": np.stack(covs), "eeg": np.stack(eeg),
            "wcov": np.stack(wcov), "weeg": np.stack(weeg)}


def assemble(parts: list, out_dir: str | Path) -> dict:
    """Write c3/ and c4/ (meta.npz, covs.npy, eeg.npy); every covariance checked finite and positive definite."""
    out_dir = Path(out_dir)
    meta = np.concatenate([p["meta"] for p in parts])
    for sub, kc, ke in (("c3", "covs", "eeg"), ("c4", "wcov", "weeg")):
        d = out_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        for key, fname in ((kc, "covs.npy"), (ke, "eeg.npy")):
            first = parts[0][key]
            mm = np.lib.format.open_memmap(d / fname, mode="w+", dtype=first.dtype, shape=(meta.shape[0],) + first.shape[1:])
            i = 0
            for p in parts:
                a = p[key]
                if not np.all(np.isfinite(a)):
                    raise FloatingPointError("non-finite window")
                if key == kc and np.linalg.eigvalsh(a.reshape(-1, a.shape[-1], a.shape[-1])).min() <= 0:
                    raise FloatingPointError("non-positive-definite covariance")
                mm[i:i + a.shape[0]] = a
                i += a.shape[0]
            mm.flush()
            del mm
        np.savez(d / "meta.npz", **{f: meta[:, j] for j, f in enumerate(META_FIELDS)}, columns=np.array(META_FIELDS))
    return {"trials": int(meta.shape[0]), "participants": int(np.unique(meta[:, 0]).size),
            "c3": {"covs": [int(meta.shape[0]), 20, 20], "eeg": [int(meta.shape[0]), 20, 512]},
            "c4": {"covs": [int(meta.shape[0]), len(WINDOWS), 20, 20], "eeg": [int(meta.shape[0]), len(WINDOWS), 20, 256]}}
