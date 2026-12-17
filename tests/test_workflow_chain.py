"""Synthetic hand-offs between workflows (CPU, about 40 s): refits-classical -> recovery; refits-classical ->
matched-classical -> matched-analyse (with the classical parity gate). Also the input checks: missing or empty unit
folders, parameter lock of an output folder, conflicting merged units, refit specs a scheme cannot provide.
SYNTHETIC DATA only."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eeg_label_auditing import recovery, units
from eeg_label_auditing.workflows import synthetic

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    w = tmp_path_factory.mktemp("chain") / "work dir"
    synthetic.make_store(w / "store", participants=4, trials=40)
    r = run("refits-classical", "--store", w / "store", "--cohort", "dreyer2023", "--stage", "all", "--out", w / "units" / "classical", "--workers", 4)
    assert r.returncode == 0, r.stderr
    return w


def test_refits_to_recovery(chain):
    out = chain / "results" / "classical.json"                       # results/ does not exist yet
    r = run("recovery", "--kind", "classical", "--units", chain / "units" / "classical", "--out", out)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert res["n_participants"] == 4 and all(f"C{i}" in res for i in range(6))


def test_refits_to_matched_analysis(chain):
    r = run("matched-classical", "--store", chain / "store", "--refits", chain / "units" / "classical", "--out", chain / "units" / "matched", "--workers", 4)
    assert r.returncode == 0, r.stderr
    out = chain / "results" / "matched.json"
    r = run("matched-analyse", "--refits", chain / "units" / "classical", "--matched", chain / "units" / "matched", "--out", out)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert res["E1_P_primary_k10"]["contrasts"]
    for blk in res["E1_P_primary_k10"]["contrasts"].values():
        assert blk["primary"]["newcombe_method"] == 10


def test_ra1_sensitivity_table_and_recheck(chain, tmp_path):
    """RA-1 is added without changing any frozen family; its table rechecks from counts; a corrupted value is caught."""
    base, sens = chain / "results" / "matched.json", tmp_path / "matched_ra1.json"
    if not base.exists():
        pytest.skip("needs test_refits_to_matched_analysis first")
    r = run("matched-analyse", "--refits", chain / "units" / "classical", "--matched", chain / "units" / "matched",
            "--sensitivity", "ra1", "--out", sens)
    assert r.returncode == 0, r.stderr
    a, b = json.loads(base.read_text()), json.loads(sens.read_text())
    assert set(b) - set(a) == {"RA1_post_outcome"}
    for k in a:
        if k != "compute":
            assert a[k] == b[k], k                                   # frozen families and tables unchanged
    fam = b["RA1_post_outcome"]["family"]
    assert fam["m"] == len(fam["contrasts"]) and all(k.endswith("LD_HTc-IRL") for k in fam["contrasts"])
    r = run("contrast-table", "--analysis", sens, "--out", tmp_path / "t")
    assert r.returncode == 0, r.stderr
    rows = units.read_tsv(tmp_path / "t" / "RA1_contrasts.tsv")
    assert {x["family"] for x in rows} == {"RA-1 (post-outcome): LD-HTc vs IRL-rho", "E1-P (frozen primary): LD-RR vs IRL-rho",
                                           "S8 (frozen secondary): LD-HTc vs IRL-HTc"}
    r = run("recheck-contrasts", "--table", tmp_path / "t" / "RA1_contrasts.tsv", "--out", tmp_path / "c")
    assert r.returncode == 0, r.stdout + r.stderr
    rows[0]["m10_hi_A_minus_B"] = repr(float(rows[0]["m10_hi_A_minus_B"]) + 1e-6)          # negative control
    units.atomic_tsv(tmp_path / "bad.tsv", rows)
    r = run("recheck-contrasts", "--table", tmp_path / "bad.tsv", "--out", tmp_path / "c2")
    assert r.returncode == 5 and "1 mismatches" in r.stdout
    rows[0]["m10_hi_A_minus_B"] = units.read_tsv(tmp_path / "t" / "RA1_contrasts.tsv")[0]["m10_hi_A_minus_B"]
    rows[1]["mcnemar_p"] = "nan"                                                          # a NaN cell after the first column
    units.atomic_tsv(tmp_path / "nan.tsv", rows)
    r = run("recheck-contrasts", "--table", tmp_path / "nan.tsv", "--out", tmp_path / "c3")
    assert r.returncode == 5 and "1 mismatches" in r.stdout


def test_ra4_ra5_recovery_options(chain, tmp_path):
    """--a0-clip n0 and --census leave the reported recovery output unchanged; compare-verdicts reads both."""
    u = chain / "units" / "classical"
    base, alt, cen = tmp_path / "base.json", tmp_path / "n0.json", tmp_path / "census.tsv"
    assert run("recovery", "--kind", "classical", "--units", u, "--out", base).returncode == 0
    r = run("recovery", "--kind", "classical", "--units", u, "--census", cen, "--out", tmp_path / "same.json")
    assert r.returncode == 0, r.stderr
    a, b = json.loads(base.read_text()), json.loads((tmp_path / "same.json").read_text())
    assert {k: v for k, v in a.items() if k != "compute"} == {k: v for k, v in b.items() if k != "compute"}
    rows = units.read_tsv(cen)
    assert rows and all(int(x["n_participants"]) == 4 for x in rows)
    r = run("recovery", "--kind", "classical", "--units", u, "--a0-clip", "n0", "--out", alt)
    assert r.returncode == 0, r.stderr
    assert json.loads(alt.read_text())["a0_clip"] == "n0" and "a0_clip" not in a
    r = run("compare-verdicts", "--base", base, "--alternative", alt, "--out", tmp_path / "cv")
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "cv" / "VERDICTS_SUMMARY.json").read_text())["boolean_leaves_compared"] > 0


def test_decision_flags_between_variants(chain, tmp_path):
    u = chain / "units" / "classical"
    for v in ("R", "ARMS_C"):
        assert run("recovery", "--kind", "classical", "--units", u, "--variant", v, "--out", tmp_path / f"{v}.json").returncode == 0
    r = run("decision-flags", "--study", f"syn=classical:{tmp_path / 'R.json'},{tmp_path / 'ARMS_C.json'}", "--out", tmp_path / "df")
    assert r.returncode == 0, r.stderr
    s = json.loads((tmp_path / "df" / "DECISION_FLAGS_SUMMARY.json").read_text())
    assert s["per_study"]["syn"]["recovery_decisions"] > 0
    r = run("decision-flags", "--study", f"syn=classical:{tmp_path / 'R.json'},{tmp_path / 'R.json'}", "--out", tmp_path / "same")
    assert json.loads((tmp_path / "same" / "DECISION_FLAGS_SUMMARY.json").read_text())["recovery_changed"] == 0   # negative control


def test_ra5_matched_census(chain, tmp_path):
    base = chain / "results" / "matched.json"
    if not base.exists():
        pytest.skip("needs test_refits_to_matched_analysis first")
    out = tmp_path / "m.json"
    r = run("matched-analyse", "--refits", chain / "units" / "classical", "--matched", chain / "units" / "matched",
            "--sensitivity", "census", "--out", out)
    assert r.returncode == 0, r.stderr
    a, b = json.loads(base.read_text()), json.loads(out.read_text())
    assert set(b) - set(a) == {"RA5_census_E1"} and all(a[k] == b[k] for k in a if k != "compute")
    rows = b["RA5_census_E1"]["rows"]
    det = a["detection_table_classical"]
    for x in rows:
        d = det[f"classical|{x['cell']}|{x['arm']}|k{x['k']}"]
        assert x["rate_incl_undefined"] == d["rate"] and x["n_nan_p"] == d["undefined"]     # same denominators as reported


def test_parameter_lock(chain):
    r = run("refits-classical", "--store", chain / "store", "--cohort", "dreyer2023", "--stage", "all", "--decoders", "TSLR",
            "--out", chain / "units" / "classical")
    assert r.returncode != 0 and "other parameters" in r.stderr and "decoders" in r.stderr and "Traceback" not in r.stderr


def test_conflicting_merge_is_an_error(chain, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    src = units.unit_path(chain / "units" / "classical", 1)
    shutil.copy(src, a / src.name)
    u = units.load(src)
    u["G500__TSLR__pred"] = 1 - u["G500__TSLR__pred"]
    units.atomic_savez(b / src.name, **u)
    with pytest.raises(RuntimeError, match="disagrees"):
        list(recovery.iter_units([a, b]))
    assert len(list(recovery.iter_units([a, a]))) == 1                 # identical copies merge


def test_scheme_without_requested_dose(chain, tmp_path):
    r = run("refits-classical", "--store", chain / "store", "--cohort", "dreyer2023", "--scheme", "partition_v1", "--out", tmp_path / "o")
    assert r.returncode != 0 and "scheme partition_v1 has 0" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("cmd", [
    ("recovery", "--kind", "classical", "--units", "{e}", "--out", "{t}/x.json"),
    ("matched-analyse", "--refits", "{a}", "--matched", "{a}", "--out", "{t}/x.json"),
    ("external-recipe-analyse", "--units", "{a}", "--out", "{t}/x.json"),
    ("label-free", "--store", "{a}", "--out", "{t}/x.json"),
])
def test_missing_or_empty_inputs(tmp_path, cmd):
    empty = tmp_path / "empty"
    empty.mkdir()
    args = [c.format(e=empty, a=tmp_path / "absent", t=tmp_path) for c in cmd]
    r = run(*args)
    assert r.returncode == 3 and "missing input" in r.stderr and "Traceback" not in r.stderr, r.stderr


def test_newcombe_rejects_invalid_counts():
    r = run("newcombe", 0, 0, 0, 0)
    assert r.returncode == 2 and "error" in r.stderr and "Traceback" not in r.stderr


def test_partial_unit_names_never_match(tmp_path):
    units.atomic_savez(units.unit_path(tmp_path, 7), y=np.zeros(3))
    (tmp_path / ".unit_008.partial.npz").write_bytes(b"x")              # an interrupted write
    assert [f.name for f in units.unit_files(tmp_path)] == ["unit_007.npz"]
