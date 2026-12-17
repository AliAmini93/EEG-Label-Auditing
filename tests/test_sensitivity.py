"""Sensitivity commands on SYNTHETIC cohort-level aggregates (no data): interval-rules (RA-2)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from eeg_label_auditing import interval_rules, units

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def _seg(below, above, n=32):
    return {"n": n, "interval": {"ref_minus_L0": {"p_less": below}, "U0_minus_ref": {"p_less": above},
                                 "contradicted": bool(min(below, above) < 0.025)}}


def _net(cells):
    p = {k: (b, a) for k, (b, a) in cells.items()}
    h = interval_rules.path_a(p)
    return {"all": {"leaky_cells": {k: {"reference": {"n": 54}, "interval": {
        "p_wrong_side_below_L0": b, "p_wrong_side_above_U0": a, "contradicted": h[k]["contradicted"],
        "wrong_side_holm_p": {"below_L0": h[k]["holm_below"], "above_U0": h[k]["holm_above"]}}} for k, (b, a) in cells.items()}}}


def test_interval_rules_command(tmp_path):
    seg = {"cells": {"DW|bandpower5nn": _seg(0.01038, 0.7), "DW|lr": _seg(0.4, 0.8), "DW|svm": _seg(0.5, 0.9)}}
    net = _net({"W500|EEGNet": (0.001, 0.9), "W500|Shallow": (0.3, 0.02)})
    (tmp_path / "seg.json").write_text(json.dumps(seg))
    (tmp_path / "net.json").write_text(json.dumps(net))
    r = run("interval-rules", "--input", f"segment:deap_arousal={tmp_path / 'seg.json'}", f"network:net_a={tmp_path / 'net.json'}",
            "--out", tmp_path / "out")
    assert r.returncode == 0, r.stderr
    rows = units.read_tsv(tmp_path / "out" / "RA2_interval_rule.tsv")
    s = json.loads((tmp_path / "out" / "RA2_summary.json").read_text())
    assert len(rows) == 5 and s["checks"]["historical_flags_reproduced_by_their_own_rule"] and s["checks"]["stored_path_A_holm_p_equal"]
    changed = [(c["family"], c["cell"]) for c in s["changed_under_path_A"]]
    assert changed == [("deap_arousal", "DW|bandpower5nn")]          # 6 x 0.01038 = 0.062 under a uniform Path A


def test_interval_rules_needs_inputs(tmp_path):
    r = run("interval-rules", "--out", tmp_path / "o")
    assert r.returncode != 0 and "--archive" in r.stderr
    r = run("interval-rules", "--archive", tmp_path, "--out", tmp_path / "o")
    assert r.returncode == 3 and "missing input" in r.stderr


def test_copies_families_keyed_on_suffix_not_label():
    """HS-Stroke copies families are recognised by their suffixes whatever the label (no double counting)."""
    from eeg_label_auditing import interval_rules as ir

    def cell(pb, pa, stored):
        return {"interval": {"ref_minus_L0": {"p_less": pb}, "U0_minus_ref": {"p_less": pa}, "contradicted": stored}, "n": 20}

    agg = {"cells": {"HR|waveform|TSLR": cell(0.4, 0.02, True), "HR|row|TSLR": cell(0.5, 0.3, False)}}
    prim, extra = ir.families({"copies": {"hs": agg}})
    assert sorted(prim) == ["hs:pooled", "hs:row_only", "hs:waveform_only"]
    s = ir.analyse(prim, extra)["summary"]
    assert s["distinct_declared_cells"] == 2                       # 4 rows (separate + pooled), 2 distinct cells
    assert s["hsstroke_separate_vs_pooled_differ"] == ["HR|waveform|TSLR"]   # Holm 0.04 over 2 p values vs 0.08 over 4
