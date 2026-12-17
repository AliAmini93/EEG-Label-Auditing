"""F4 cancellation check on SYNTHETIC data: flip design, refits-lowdose --module F4 -> cancellation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from eeg_label_auditing import designs as ds
from eeg_label_auditing import units
from eeg_label_auditing.workflows import synthetic

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def test_f4_design():
    y = np.tile([0, 1], 50)
    f, d, m = ds.f4_flips(y, 3)
    assert f.shape == (49, 100) and not f[0].any() and m[0] == -1 and (m[1:25] == 0).all() and (m[25:] == 1).all()
    for r in np.flatnonzero(m == 1):                       # exact count: round(q n_c) trials of each true class
        assert f[r][y == 0].sum() == f[r][y == 1].sum() == round(d[r] * 50)
    assert np.array_equal(ds.f4_flips(y, 3)[0], f) and not np.array_equal(ds.f4_flips(y, 4)[0], f)


def test_f4_chain(tmp_path):
    synthetic.make_store(tmp_path / "store", participants=3, trials=40)
    r = run("refits-lowdose", "--store", tmp_path / "store", "--cohort", "dreyer2023", "--module", "F4", "--out", tmp_path / "u", "--workers", 3)
    assert r.returncode == 0, r.stderr
    u = units.load(next(iter(units.unit_files([tmp_path / "u"]))))
    assert "flip_mode" in u and {"G2000__TSLR__pred", "N2000__CSPLDA__pred"} <= set(u)
    r = run("cancellation", "--units", tmp_path / "u", "--cohort", "synthetic", "--out", tmp_path / "f4.json")
    assert r.returncode == 0, r.stderr
    out = json.loads((tmp_path / "f4.json").read_text())
    assert out["n_participants"] == 3 and list(out["cells"]) == [f"{q}|{d}" for q in (0.05, 0.5) for d in ("TSLR", "TSSVM", "MDM", "CSPLDA")]
    c = out["cells"]["0.05|TSLR"]
    assert {"holm_p", "p_greater", "p_less", "n_positive"} <= set(c["N2000_independent_minus_exact_count"])
    assert "holm_p" not in c["tau_G2000_independent"] and "holm_p_detect" in c["tau_N2000_exact_count"]
    # negative control: units whose flips do not follow the F4 stream are refused
    f = next(iter(units.unit_files([tmp_path / "u"])))
    z = units.load(f)
    z["flip"] = np.roll(z["flip"], 1, axis=1)
    np.savez_compressed(f, **z)
    r = run("cancellation", "--units", tmp_path / "u", "--cohort", "synthetic", "--out", tmp_path / "bad.json")
    assert r.returncode != 0 and "differ from the F4 design" in r.stderr
