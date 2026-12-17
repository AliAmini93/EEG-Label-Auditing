"""Exploratory temporal-structure commands on SYNTHETIC data: neighbour-labels and blocked-reference."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from eeg_label_auditing.workflows import neighbour as nb
from eeg_label_auditing.workflows import synthetic

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def test_neighbours_stay_within_a_run():
    rec = np.repeat([0, 1], 5)
    flip = np.zeros((1, 10), bool)
    flip[0, 4] = True                                          # last trial of run 0
    n1 = nb.neighbour_flags(flip, rec, 1)[0]
    assert n1.tolist() == [False, False, False, True, False, False, False, False, False, False]
    same, cnt = nb.same_label_neighbours(np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0]), rec, 1)
    assert cnt.tolist() == [1, 2, 2, 2, 1, 1, 2, 2, 2, 1] and same[0] == 1 and same[4] == 0


def test_contiguous_folds_are_fifths_of_each_run():
    rec = np.repeat([0, 1], [10, 15])
    f = nb.contiguous_folds(rec)
    assert f[:10].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4] and np.bincount(f[10:]).tolist() == [3, 3, 3, 3, 3]


def test_neighbour_and_blocked_commands(tmp_path):
    synthetic.make_store(tmp_path / "store", participants=3, trials=40)
    r = run("refits-classical", "--store", tmp_path / "store", "--cohort", "dreyer2023", "--stage", "all", "--refits", "0.05:20",
            "--decoders", "MDM,TSLR", "--pipelines", "G500,W500", "--no-selection", "--out", tmp_path / "u", "--workers", 3)
    assert r.returncode == 0, r.stderr
    r = run("neighbour-labels", "--units", tmp_path / "u", "--cohort", "synthetic", "--out", tmp_path / "n.json")
    assert r.returncode == 0, r.stderr
    out = json.loads((tmp_path / "n.json").read_text())
    assert sorted(out["cells"]) == ["G500|MDM", "G500|TSLR", "W500|MDM", "W500|TSLR"] and out["inputs"] == ["u"]
    assert all(c["n"] == 3 for c in out["cells"].values())
    r = run("neighbour-labels", "--units", tmp_path / "u", tmp_path / "u", "--cohort", "synthetic", "--out", tmp_path / "dup.json")
    assert r.returncode != 0 and "more than one --units directory" in r.stderr          # never counted twice
    r = run("blocked-reference", "--store", tmp_path / "store", "--cohort", "synthetic", "--workers", 3, "--out", tmp_path / "b.json")
    assert r.returncode == 0, r.stderr
    b = json.loads((tmp_path / "b.json").read_text())
    assert b["n_participants"] == 3 and list(b["decoders"]) == ["TSLR", "TSSVM", "MDM", "TS1NN"]
    assert 0 <= b["decoders"]["MDM"]["participants_with_positive_difference"] <= 3
