"""Window-local filtering, resampling and OAS covariance (the window-building recipe of the covariance and EEG stores).

Each window is band-passed FROM ITS OWN FIRST SAMPLE by a causal 4th-order Butterworth (second-order sections),
steady-state initial conditions scaled by the window's first sample per channel; EEG store 4-40 Hz then polyphase
512 -> 128 Hz (up 1, down 4), float32; covariance store 8-30 Hz then OAS shrinkage (alpha = mean(S^2), mu = tr(S)/p,
shrinkage min((alpha + mu^2) / ((n + 1)(alpha - mu^2 / p)), 1)) plus a diagonal floor max(1e-10 mu, 1e-12). Inputs in
microvolts. Only scipy is used. This is the separately written implementation used for the data-integrity rebuild; the
original builders used vendored helpers with the same recipe.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi


@lru_cache(maxsize=8)
def _sos(lo: float, hi: float, fs: float, order: int = 4):
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sos, sosfilt_zi(sos)


def bandpass_window(seg: np.ndarray, lo: float, hi: float, fs: float) -> np.ndarray:
    """seg (channels, samples) -> causally filtered (channels, samples), state started at each channel's first sample."""
    sos, zi = _sos(float(lo), float(hi), float(fs))
    seg = np.asarray(seg, dtype=np.float64)
    out, _ = sosfilt(sos, seg, axis=1, zi=_zi_axis1(zi, seg))
    return out


def _zi_axis1(zi: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Initial conditions shaped for filtering along axis 1 of a (channels, samples) array: (sections, channels, 2)."""
    return zi[:, None, :] * seg[:, 0][None, :, None]


def eeg_window(seg: np.ndarray, fs: float = 512.0) -> np.ndarray:
    """EEG-store window: 4-40 Hz causal filter, polyphase 1:4, float32."""
    return resample_poly(bandpass_window(seg, 4.0, 40.0, fs), 1, 4, axis=1).astype(np.float32)


def oas(x_t_by_ch: np.ndarray) -> np.ndarray:
    """Documented OAS-shrunk covariance with diagonal floor. x (samples, channels)."""
    x = np.asarray(x_t_by_ch, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n, p = x.shape
    s = (x.T @ x) / n
    mu = float(np.trace(s)) / p
    alpha = float(np.mean(s * s))
    den = (n + 1.0) * (alpha - mu * mu / p)
    shrink = 1.0 if den == 0 else min((alpha + mu * mu) / den, 1.0)
    c = (1.0 - shrink) * s
    c[np.diag_indices(p)] += shrink * mu + max(1e-10 * mu, 1e-12)
    return c


def cov_window(seg: np.ndarray, fs: float = 512.0) -> np.ndarray:
    """Covariance-store window: 8-30 Hz causal filter, OAS + floor."""
    return oas(bandpass_window(seg, 8.0, 30.0, fs).T)
