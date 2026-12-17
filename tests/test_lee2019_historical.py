"""Historical Lee2019 stores (c3 4-s, c4 six windows) from SYNTHETIC MAT files; label-free on the c3 store."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eeg_label_auditing.data import lee2019_historical as lh

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def write_mat(folder: Path, subj: int, seed: int = 0) -> None:
    """Two sessions x two parts, 100 cues 100 samples apart (windows overlap; layout test only), 22 channels."""
    import scipy.io as sio

    rng = np.random.default_rng([seed, subj])
    chans = list(lh.CHANNELS) + ["EMG1", "EMG2"]
    for sess in (1, 2):
        parts = {}
        for part in ("EEG_MI_train", "EEG_MI_test"):
            onsets = 3000 + 100 * np.arange(100)
            labels = np.tile([1, 2], 50)
            parts[part] = {"x": rng.standard_normal((onsets[-1] + 4100, len(chans))), "t": onsets, "y_dec": labels,
                           "fs": 1000, "chan": np.array(chans, dtype=object)}
        sio.savemat(folder / f"sess{sess:02d}_subj{subj:02d}_EEG_MI.mat", parts)


def test_historical_oas_order_and_filter():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 4))
    c = lh.oas_cov(x)
    assert np.allclose(c, c.T) and np.linalg.eigvalsh(c).min() > 0
    from eeg_label_auditing import windowing
    assert np.max(np.abs(c - windowing.oas(x))) < 1e-12               # same estimator; summation order may differ
    y = lh.causal_bandpass(rng.standard_normal((3, 2000)), 8.0, 30.0, 1000)
    assert y.shape == (3, 2000) and np.isfinite(y).all()


def test_build_historical_and_label_free(tmp_path):
    pytest.importorskip("scipy.io")
    raw = tmp_path / "raw"
    raw.mkdir()
    for s in (1, 2):
        write_mat(raw, s)
    r = subprocess.run([sys.executable, "-m", "eeg_label_auditing", "build-store", "--cohort", "lee2019", "--recipe", "historical",
                        "--data", raw, "--limit", "2", "--workers", "2", "--out", tmp_path / "st"], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "st" / "parts_historical").is_dir() and not (tmp_path / "st" / "parts").exists()   # recipes never share parts
    m = np.load(tmp_path / "st" / "c3" / "meta.npz")
    assert list(m["columns"]) == list(lh.META_FIELDS) and m["subject"].size == 800
    assert sorted(set(m["run"].tolist())) == [0, 1, 2, 3] and sorted(set(m["session"].tolist())) == [1, 2]
    assert np.load(tmp_path / "st" / "c3" / "covs.npy", mmap_mode="r").shape == (800, 20, 20)
    assert np.load(tmp_path / "st" / "c3" / "eeg.npy", mmap_mode="r").shape == (800, 20, 512)
    assert np.load(tmp_path / "st" / "c4" / "covs.npy", mmap_mode="r").shape == (800, 6, 20, 20)
    assert np.load(tmp_path / "st" / "c4" / "eeg.npy", mmap_mode="r").shape == (800, 6, 20, 256)
    r = subprocess.run([sys.executable, "-m", "eeg_label_auditing", "label-free", "--store", tmp_path / "st" / "c3", "--flips", "1",
                        "--cohort", "synthetic", "--out", tmp_path / "lf.json"], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr
    out = json.loads((tmp_path / "lf.json").read_text())
    assert out["n_participants"] == 2 and out["predictions_changed_by_flipping_test_labels"] == 0
    r = subprocess.run([sys.executable, "-m", "eeg_label_auditing", "build-store", "--cohort", "dreyer2023", "--recipe", "historical",
                        "--data", raw, "--out", tmp_path / "x"], capture_output=True, text=True, env=ENV)
    assert r.returncode != 0 and "Lee2019 only" in r.stderr
