"""numerics-probe and numerics-compare on SYNTHETIC data and units (CPU)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eeg_label_auditing.workflows import numerics_probe as npb

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def test_probe_cpu_deterministic(tmp_path):
    pytest.importorskip("torch")
    r = run("numerics-probe", "--device", "cpu", "--networks", "Shallow", "--epochs", "2", "--positive-control", "1e-3",
            "--expect-identical", "--out", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((tmp_path / "PROBE_RECEIPT.json").read_text())
    assert s["summary"]["all_targets_bit_identical"] and s["summary"]["positive_control_detected"]
    assert s["summary"]["interventions_reached_sibling"] and s["state_matches_profile"]
    assert s["group_layouts"]["probe"]["group_sizes"] == [7]


def test_noise_share_properties():
    rng = np.random.default_rng(0)
    A = rng.normal(0, 1, (30, 10))
    z = npb.noise_share(A, A.copy(), n_boot=200)
    assert z["rho"] == 0 and z["rho_mean"] == 0 and z["share_of_refits_changed"] == 0
    B = A + rng.normal(0, 0.1, A.shape)                    # independent noise: rho about 0.1 / sqrt(2) relative to sd 1, x sqrt(2) by construction
    s = npb.noise_share(A, B, n_boot=200)
    assert 0.05 < s["rho"] < 0.15 and s["rho_gate"] == max(s["rho"], s["rho_mean"]) and s["rho_gate_boot_lo"] <= s["rho_gate"]


def test_compare_two_executions(tmp_path):
    rng = np.random.default_rng(2)
    for side in ("a", "b"):
        (tmp_path / side).mkdir()
    for pid in (1, 2, 3):
        y = rng.integers(0, 2, 20)
        trial = np.repeat(np.arange(20), 2)
        p = rng.integers(0, 2, (6, 40)).astype(np.int8)
        q = p.copy()
        q[1:, :pid] = 1 - q[1:, :pid]                     # pid predictions per refit differ in execution b
        for side, pred in (("a", p), ("b", q)):
            np.savez_compressed(tmp_path / side / f"unit_{pid:03d}.npz", y=y.astype(np.int8), flip=np.zeros((6, 20), bool),
                                dose=np.zeros(6), **{"G500__trial": trial.astype(np.int16), "G500__EEGNet__pred": pred})
    r = run("numerics-compare", "--a", tmp_path / "a", "--b", tmp_path / "b", "--out", tmp_path / "o")
    assert r.returncode == 0, r.stderr
    from eeg_label_auditing import units
    row = units.read_tsv(tmp_path / "o" / "NUMERICS_COMPARE.tsv")[0]
    assert int(row["predictions_identical"]) == 3 * 240 - 5 * (1 + 2 + 3)
    assert 0 < float(row["accuracy_share_of_refits_changed"]) <= 1   # two flips can cancel in the accuracy
