"""compare-stores tiers on SYNTHETIC stores, with positive and negative controls."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from eeg_label_auditing.data import stores
from eeg_label_auditing.workflows import integrity, synthetic

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def test_tiers():
    rng = np.random.default_rng(0)
    old = rng.standard_normal((4, 2, 3, 50)).astype(np.float32)
    new = old.copy()
    new[1, 0, 0, 0] += np.float32(1e-6) * abs(old[1, 0, 0, 0])            # tiny: T1
    new[2, 1, 2, 5] += 1.0                                                  # large: T2
    t, _, _ = integrity.tiers_eeg(new, old)
    assert t.tolist() == [[0, 0], [1, 0], [0, 2], [0, 0]]
    c = np.einsum("...ij,...kj->...ik", old[..., :8].astype(np.float64), old[..., :8].astype(np.float64)) + np.eye(3)
    c2 = c.copy()
    c2[0, 0] *= 1 + 1e-12
    c2[3, 1] *= 1.01
    tc, _ = integrity.tiers_cov(c2, c)
    assert tc.tolist() == [[1, 0], [0, 0], [0, 0], [0, 2]]


def test_compare_stores_cli(tmp_path):
    synthetic.make_store(tmp_path / "a", participants=2, trials=20)
    synthetic.make_store(tmp_path / "b", participants=2, trials=20)          # same seed: identical rebuild
    r = run("compare-stores", "--new", tmp_path / "b", "--old", tmp_path / "a", "--out", tmp_path / "same.json")
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((tmp_path / "same.json").read_text())
    assert s["pass"] and s["stores"]["covs"]["T0"] == 40 * 5 and s["stores"]["eeg"] == "not present in both stores"
    shutil.copytree(tmp_path / "b", tmp_path / "c")
    x = np.load(tmp_path / "c" / stores.COVS)
    x[0, 0] *= 1.5                                                           # one T2 window of 200: share 0.995 < 0.999
    np.save(tmp_path / "c" / stores.COVS, x)
    r = run("compare-stores", "--new", tmp_path / "c", "--old", tmp_path / "a", "--out", tmp_path / "bad.json")
    assert r.returncode == 5
    b = json.loads((tmp_path / "bad.json").read_text())
    assert b["stores"]["covs"]["T2"] == 1 and not b["pass"]
    m = dict(np.load(tmp_path / "b" / stores.META))
    m["label"] = m["label"][::-1].copy()                                     # meta differs: fail even with equal arrays
    np.savez(tmp_path / "b" / stores.META, **m)
    r = run("compare-stores", "--new", tmp_path / "b", "--old", tmp_path / "a", "--out", tmp_path / "meta.json")
    assert r.returncode == 5 and not json.loads((tmp_path / "meta.json").read_text())["meta_equal"]["label"]
    m = dict(np.load(tmp_path / "a" / stores.META))
    m.pop("onset")                                                           # a meta field missing in one store fails
    np.savez(tmp_path / "b" / stores.META, **m)
    r = run("compare-stores", "--new", tmp_path / "b", "--old", tmp_path / "a", "--out", tmp_path / "field.json")
    f = json.loads((tmp_path / "field.json").read_text())
    assert r.returncode == 5 and f["meta_fields_in_one_store_only"] == ["onset"] and all(f["meta_equal"].values())


def test_integrity_units_pass_and_corrupted_flip_fails(tmp_path):
    synthetic.make_store(tmp_path / "store", participants=2, trials=40)
    r = run("refits-classical", "--store", tmp_path / "store", "--cohort", "dreyer2023",
            "--decoders", "MDM", "--pipelines", "G500", "--refits", "0.05:2,0.5:1",
            "--out", tmp_path / "u", "--workers", 1)
    assert r.returncode == 0, r.stderr
    r = run("integrity-units", "--meta", tmp_path / "store", "--store", f"c1:{tmp_path / 'u'}",
            "--pipelines", "G500", "--scheme", "v2", "--refits", "0.05:2,0.5:1", "--out", tmp_path / "ok.json")
    assert r.returncode == 0, r.stdout + r.stderr
    ok = json.loads((tmp_path / "ok.json").read_text())
    assert ok["pass"] and ok["stores"]["c1"]["all_equal"] and ok["stores"]["c1"]["units"] == 2
    assert "unit_" not in (tmp_path / "ok.json").read_text()

    uf = sorted((tmp_path / "u").glob("unit_*.npz"))[0]
    d = dict(np.load(uf, allow_pickle=False))
    d["flip"] = d["flip"].copy()
    d["flip"][1, 0] = ~d["flip"][1, 0]
    np.savez(uf, **d)
    r = run("integrity-units", "--meta", tmp_path / "store", "--store", f"c1:{tmp_path / 'u'}",
            "--pipelines", "G500", "--scheme", "v2", "--refits", "0.05:2,0.5:1", "--out", tmp_path / "bad.json")
    assert r.returncode == 5
    bad = json.loads((tmp_path / "bad.json").read_text())
    assert not bad["pass"] and bad["stores"]["c1"]["flip_equal"] == 1


def test_integrity_raw_missing_dir(tmp_path):
    r = run("integrity-raw", "--data", tmp_path / "empty", "--out", tmp_path / "r.json")
    assert r.returncode == 3 and "missing input" in r.stderr
