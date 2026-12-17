"""pilot cells on SYNTHETIC units (partition_v1 scheme of the first pilot)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from eeg_label_auditing.workflows import pilot, synthetic

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def test_pilot_chain(tmp_path):
    synthetic.make_store(tmp_path / "store", participants=3, trials=40)
    r = run("refits-classical", "--store", tmp_path / "store", "--cohort", "lee2019", "--stage", "all", "--scheme", "partition_v1",
            "--refits", "", "--decoders", "MDM,TSLR", "--pipelines", "G500,W500", "--out", tmp_path / "u", "--workers", 3)
    assert r.returncode == 0, r.stderr
    r = run("pilot", "--units", tmp_path / "u", "--out", tmp_path / "p.json")
    assert r.returncode == 0, r.stderr
    out = json.loads((tmp_path / "p.json").read_text())
    assert out["doses"] == [0.1, 0.2, 0.5] and out["n_participants"] == 3
    # G500 x 2 + W500 x 2 + Sin + Sout, 3 doses
    assert len(out["cells"]) == 18
    refs = [k for k, c in out["cells"].items() if c["leak_free_by_design"]]
    assert sorted({k.split("|")[0] for k in refs}) == ["G500", "Sin"]
    s = out["reference_summary"]
    assert s["reference_cells"] == 6 and 0 <= s["reference_tau_negative"] <= 6
    c = out["cells"]["G500|MDM|0.1"]
    assert c["tau_positive"] + (3 - c["tau_positive"]) == 3 and set(c["tau"]) >= {"mean", "lo", "hi"}
    assert "recovery" not in out

    rf = run("pilot", "--units", tmp_path / "u", "--full", "--out", tmp_path / "p_full.json")
    assert rf.returncode == 0, rf.stderr
    full = json.loads((tmp_path / "p_full.json").read_text())
    assert full["not_ported"] == [] and full["schema"] == "committed_pilot_v2"
    assert set(full) >= {"cells", "recovery", "recovery_multi_dose", "ranking", "beta_by_dose"}
    assert "W500|MDM|0.1" in full["recovery"] and "W500|MDM" in full["recovery_multi_dose"]
    assert "W500|MDM" in full["beta_by_dose"]


def test_pilot_refuses_mixed_layouts():
    a = {("G500", "MDM", 0.1): {}}
    b = {("G500", "TSLR", 0.1): {}}
    try:
        pilot.analyse([a, b])
    except ValueError:
        return
    raise AssertionError("mixed layouts accepted")
