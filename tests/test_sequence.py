"""Label-sequence structure (R19-H, re-derived recipe) on SYNTHETIC label sequences."""

import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from eeg_label_auditing import sequence

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def test_alternating_and_blocked_sequences():
    y, run = np.tile([0, 1], 120), np.repeat(np.arange(6), 40)            # 6 runs x 40 trials, alternating
    s = sequence.participant_shares(y, run)
    assert s[1] == 0.0 and s[2] == 1.0 and s[3] == 0.0 and s[4] == 1.0
    assert sequence.expected_shuffled(y, run) == Fraction(19, 39)  # balanced runs of 40: (n/2 - 1)/(n - 1)
    y2 = np.tile(np.repeat([0, 1], 20), 6)                                  # blocks of 20 within each run
    assert sequence.participant_shares(y2, run)[1] == 38 / 39             # pairs never cross a run boundary


def test_shuffled_sequences_match_expectation():
    rng = np.random.default_rng(0)
    seqs = [(np.concatenate([rng.permutation(np.repeat([0, 1], 50)) for _ in range(4)]), np.repeat(np.arange(4), 100))
            for _ in range(300)]
    c = sequence.cohort(seqs)
    e = c["expected_if_shuffled_without_replacement"]
    assert e == float(Fraction(49, 99))
    for k in (1, 2, 3, 4):
        x = c[f"share_same_label_at_lag{k}"]
        assert x["lo"] <= e <= x["hi"] or abs(x["mean"] - e) < 0.01


def test_label_sequence_cli(tmp_path):
    d = tmp_path / "u"
    d.mkdir()
    for pid in (1, 2, 3):
        np.savez_compressed(d / f"unit_{pid:03d}.npz", y=np.tile([0, 1], 60).astype(np.int8), rec_run=np.repeat(np.arange(3), 40).astype(np.int8))
    r = subprocess.run([sys.executable, "-m", "eeg_label_auditing", "label-sequence", "--units", d, "--label", "syn", "--out", tmp_path / "s.json"],
                       capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr
    out = json.loads((tmp_path / "s.json").read_text())["syn"]
    assert out["share_same_label_at_lag1"]["mean"] == 0.0 and out["participants"] == 3 and "not verified" in out["status"]
