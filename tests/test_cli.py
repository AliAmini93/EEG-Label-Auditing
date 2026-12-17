"""Command line: every command has --help; missing inputs fail clearly; synthetic end-to-end in a path with spaces."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eeg_label_auditing import cli

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
COMMANDS = sorted(cli.parser()._subparsers._group_actions[0].choices)


def run(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *args], capture_output=True, text=True, env=ENV, cwd=cwd)


ORIGINAL = {"synthetic-demo", "newcombe", "eligibility", "build-store", "refits-classical", "refits-lowdose", "refits-network",
            "refits-deap", "refits-copies", "matched-classical", "matched-network", "matched-analyse", "recovery", "label-free",
            "external-recipe-run", "external-recipe-analyse"}
ADDED = {"interval-rules", "make-displays", "verify-inline-tables", "contrast-table", "recheck-contrasts", "waveform-weighting",
         "compare-verdicts", "estar-inventory", "decision-flags", "numerics-probe", "numerics-compare",
         "numerics-rerun", "numerics-gates", "numerics-analyse", "label-sequence", "cancellation", "pilot",
         "neighbour-labels", "blocked-reference", "compare-stores", "integrity-raw", "integrity-units",
         "deap-decompose-analyse", "deap-loto-analyse", "deap-decompose-run", "deap-loto-run",
         "thinning-analyse", "thinning-c2s"}


def test_command_list():
    assert set(COMMANDS) == ORIGINAL | ADDED              # the 16 original commands are kept; ADDED lists the new ones


def test_cuda_requested_without_cuda_stops_without_fallback(tmp_path):
    env = {**ENV, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-m", "eeg_label_auditing", "refits-network", "--store", str(tmp_path / "s"), "--cohort",
                        "dreyer2023", "--out", str(tmp_path / "o"), "--device", "cuda"], capture_output=True, text=True, env=env)
    assert r.returncode == 4 and "CUDA is not available" in r.stderr and "Traceback" not in r.stderr


def test_external_recipe_requires_an_explicit_cohort(tmp_path):
    for i in (1, 2):
        d = tmp_path / "DATA A" / f"A{i}"
        d.mkdir(parents=True)
        for r in range(1, 7):
            (d / f"A{i}_R{r}_acquisition.gdf").write_bytes(b"")
    r = run("external-recipe-run", "--data", str(tmp_path), "--out", str(tmp_path / "o"))
    assert r.returncode != 0 and "--eligible" in r.stderr and "86" in r.stderr


@pytest.mark.parametrize("cmd", COMMANDS)
def test_help(cmd):
    r = run(cmd, "--help")
    assert r.returncode == 0 and "usage:" in r.stdout


def test_top_level_help_and_version():
    assert run("--help").returncode == 0
    assert run("--version").stdout.strip()


def test_missing_store_fails_clearly(tmp_path):
    r = run("refits-classical", "--store", str(tmp_path / "absent"), "--cohort", "dreyer2023", "--out", str(tmp_path / "o"))
    assert r.returncode == 3 and "missing input" in r.stderr


def test_missing_units_fail_clearly(tmp_path):
    r = run("matched-analyse", "--refits", str(tmp_path / "a"), "--matched", str(tmp_path / "b"), "--out", str(tmp_path / "x.json"))
    assert r.returncode == 3 and "missing input" in r.stderr and "Traceback" not in r.stderr


def test_newcombe_command():
    r = run("newcombe", "5", "9", "36", "33")
    out = json.loads(r.stdout)
    assert out["method"] == 10 and out["n"] == 83


def test_synthetic_demo_path_with_spaces(tmp_path):
    work = tmp_path / "dir with spaces" / "demo run"
    r = run("synthetic-demo", "--out", str(work), "--participants", "6", "--workers", "1")
    assert r.returncode == 0, r.stderr
    s = json.loads((work / "summary.json").read_text())
    assert s["label"].startswith("SYNTHETIC")
    w, g = s["cells"]["W500|TSLR"], s["cells"]["G500|TSLR"]
    assert w["own_label_effect_tau"]["mean"] > g["own_label_effect_tau"]["mean"]     # the planted path is seen
    assert "E_star_error" in w and "MIX_error" in w
    assert len(list((work / "units").glob("unit_*.npz"))) == 6
    assert str(tmp_path) not in json.dumps(s)                                         # no paths in the summary


def test_no_protected_values_in_logs(tmp_path):
    work = tmp_path / "demo"
    r = run("synthetic-demo", "--out", str(work), "--participants", "4", "--workers", "1")
    text = r.stdout + r.stderr
    assert "unit_" not in text and str(tmp_path) not in text
    import re
    allowed = (r"unit \d+/\d+ done in \d+s", r"[GW]\d+\|\w+: tau [-+]\d\.\d{3} \(p [^)]*\); LD \d\.\d\d vs IRL \d\.\d\d",
               r"SYNTHETIC DATA - not a result of the study")
    for line in r.stdout.splitlines():                                    # cohort-level lines only
        assert any(re.fullmatch(a, line) for a in allowed), line
