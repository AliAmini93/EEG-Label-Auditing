"""HS-Stroke store builder on SYNTHETIC MAT files (including exact copies, v3 checks and error controls)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

from eeg_label_auditing.data import hs_stroke

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}


def _write_mat(path: Path, data: np.ndarray, labels: np.ndarray, channels=hs_stroke.CHANNELS):
    dtype = np.dtype([("labels", "O"), ("value", "O")])
    cfg = np.empty((1, len(channels) + 1), dtype=dtype)
    cfg[0, 0] = (np.array(["FP1"], dtype="<U3"), np.array([[0]], dtype=np.uint8))  # inactive channel ignored
    for i, ch in enumerate(channels, start=1):
        cfg[0, i] = (np.array([ch]), np.array([[1]], dtype=np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(path, {"EEGdata": data, "EEGdatalabel": labels[:, None], "configuration_channel": cfg})


def _make_tree(tmp_path: Path, *, with_v3: bool = True, conflict_label: bool = False):
    rng = np.random.default_rng(7)
    t1 = rng.standard_normal((11, hs_stroke.N_SAMPLES)) * 1e-5
    t2 = rng.standard_normal((11, hs_stroke.N_SAMPLES)) * 1e-5
    t3 = rng.standard_normal((11, hs_stroke.N_SAMPLES)) * 1e-5
    v1_run1 = np.stack([t1, t2], axis=2)
    v1_run2 = np.stack([t1.copy(), t3], axis=2)  # t1 duplicated across runs
    v1 = tmp_path / "v1"
    _write_mat(v1 / "sub-901" / "ses-901" / "eeg" / "sub-901_ses-901_run-01_eeg.mat", v1_run1, np.array([1, 2]))
    _write_mat(v1 / "sub-901" / "ses-901" / "eeg" / "sub-901_ses-901_run-02_eeg.mat", v1_run2, np.array([2 if conflict_label else 1, 2]))
    if not with_v3:
        return v1, None
    v3 = tmp_path / "v3"
    _write_mat(v3 / "sub-901" / "ses-901" / "eeg" / "sub-901_ses-901_run-01_eeg.mat", v1_run1, np.array([1, 2]))
    _write_mat(v3 / "sub-901" / "ses-901" / "eeg" / "sub-901_ses-901_run-02_eeg.mat", t3[:, :, None], np.array([2]))
    return v1, v3


def test_hs_stroke_build_and_cli(tmp_path):
    v1, v3 = _make_tree(tmp_path)
    out = tmp_path / "store"
    r = subprocess.run(
        [sys.executable, "-m", "eeg_label_auditing", "build-store", "--cohort", "hsstroke",
         "--data", str(v1), "--v3", str(v3), "--out", str(out)],
        capture_output=True, text=True, env=ENV,
    )
    assert r.returncode == 0, r.stderr
    rec = json.loads((out / "BUILD_RECEIPT.json").read_text())
    assert rec["participants"] == 1 and rec["sessions"] == 1
    assert rec["instances"] == 4 and rec["distinct_waveforms"] == 3
    assert rec["v3_verified"] is True and rec["private_hashes_written"] is False
    assert rec["checks"]["sessions_v3_equals_distinct_v1"] == 1
    assert rec["checks"]["sessions_copy_feature_identity_checked"] == 1
    assert "sub-901" not in (out / "BUILD_RECEIPT.json").read_text()

    ins = np.load(out / "instances.npz", allow_pickle=False)
    assert ins["waveform"].tolist() == [0, 1, 0, 2]
    assert ins["canonical"].tolist() == [True, True, False, True]
    assert ins["label"].tolist() == [1, 2, 1, 2]
    dist = np.load(out / "distinct.npz", allow_pickle=False)
    assert "hash" not in dist.files
    assert dist["multiplicity"].tolist() == [2, 1, 1]
    assert np.load(out / "covs.npy").shape == (3, 11, 11)
    assert np.load(out / "eeg.npy").shape == (3, 11, 512)


def test_hs_stroke_v1_only_and_conflict_refused(tmp_path):
    v1, _ = _make_tree(tmp_path / "a", with_v3=False)
    info = hs_stroke.build_store(v1, tmp_path / "out_v1")
    assert info["v3_verified"] is False and info["distinct_waveforms"] == 3

    v1_bad, _ = _make_tree(tmp_path / "b", with_v3=False, conflict_label=True)
    try:
        hs_stroke.build_store(v1_bad, tmp_path / "out_bad")
    except RuntimeError as e:
        assert "label conflict" in str(e)
    else:
        raise AssertionError("label conflict among copies accepted")
