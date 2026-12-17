"""make-displays: vendored generators, manifest, declared post-generation edits and the font launcher.

No test reads the research archive unless ELPA_ARCHIVE_ROOT names one (then the full regeneration runs, read only,
into a temporary folder); otherwise that test is skipped and the skip is reported by pytest.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eeg_label_auditing.workflows import displays

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
GEN = displays.HERE / "generators"
FREESANS = Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf")


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def test_vendored_generators_match_their_record():
    rec = json.loads((displays.HERE / "VENDOR.json").read_text(encoding="utf-8"))
    files = {v["file"]: v for v in rec["files"]}
    on_disk = {str(p.relative_to(GEN)) for p in GEN.rglob("*.py")}
    assert on_disk == set(files)
    for rel, v in files.items():
        text = (GEN / rel).read_bytes()
        assert hashlib.sha256(text).hexdigest() == v["vendored_sha256"], rel
        for bad in (b"/media/", b"/mnt/", b"/home/", b"subprocess.run([\"git\""):
            assert bad not in text, (rel, bad)
    man = displays.manifest()
    for g in man["generator_order"] + [man["readback_script"]]:
        assert g in files, g
    assert len(man["outputs"]["figures"]) == 18 and len(man["outputs"]["tables"]) == 16


def _edits(old, new, result):
    return {"tables": {"t.tex": {"attribution": "test", "result_sha256": hashlib.sha256(result.encode()).hexdigest(),
                                 "hunks": [{"op": "replace", "at": 1, "old": old, "new": new}]}}}


def test_post_edits_apply_exactly_and_refuse_a_mismatch(tmp_path):
    d = tmp_path / displays.PK / "manuscript" / "tables"
    d.mkdir(parents=True)
    (d / "t.tex").write_text("% header\nA & 1 \\\\\nB & 2 \\\\\n", encoding="utf-8")
    want = "% header\nA & 10 \\\\\nB & 2 \\\\\n"
    rows = displays._apply_post_edits(tmp_path, _edits(["A & 1 \\\\\n"], ["A & 10 \\\\\n"], want))
    assert (d / "t.tex").read_text(encoding="utf-8") == want and rows[0]["result_equals_declared"]
    with pytest.raises(SystemExit, match="does not match"):                  # the same edit no longer matches
        displays._apply_post_edits(tmp_path, _edits(["A & 1 \\\\\n"], ["A & 10 \\\\\n"], want))


def test_declared_edits_are_labels_or_documented():
    e = json.loads((displays.HERE / "post_edits.json").read_text(encoding="utf-8"))["tables"]
    assert set(e) == {"tab_e1_primary.tex", "tab_s_e1_all.tex", "tab_s_guards.tex", "tab_s_cost.tex", "tab_s_recovery_networks.tex",
                      "tab_s_recovery_classical.tex", "tab_s_perm_nulls.tex", "tab_s_comparison_ledger.tex"}
    perm = e["tab_s_perm_nulls.tex"]["hunks"]
    changed = [(o, n) for h in perm if h["at"] > 0 for o, n in zip(h["old"], h["new"])]
    assert len(changed) == 6 and all(o.replace(" 83 &  & ", " 83 & 10 & ") == n for o, n in changed)   # only the refit count


def test_missing_archive_inputs_are_reported(tmp_path):
    r = run("make-displays", "--archive", tmp_path / "empty", "--out", tmp_path / "out")
    assert r.returncode == 3 and "missing input" in r.stderr


def test_changed_inputs_are_refused(tmp_path):
    arc = tmp_path / "arc"
    for rel in displays.manifest()["inputs"]:
        (arc / rel).parent.mkdir(parents=True, exist_ok=True)
        (arc / rel).write_text("not the archived file\n", encoding="utf-8")
    r = run("make-displays", "--archive", arc, "--out", tmp_path / "out")
    assert r.returncode != 0 and "differ from the manifest" in r.stderr


def test_output_inside_archive_is_refused(tmp_path):
    r = run("make-displays", "--archive", tmp_path, "--out", tmp_path / "out")
    assert r.returncode != 0 and "outside the archive" in r.stderr


def test_inputs_dir_missing_lists_multiple_files_and_conflicts_with_archive(tmp_path):
    r = run("make-displays", "--inputs-dir", tmp_path / "empty", "--out", tmp_path / "out")
    assert r.returncode == 3 and "29 of 29 required files" in r.stderr and "+19 more" in r.stderr
    r2 = run("make-displays", "--archive", tmp_path, "--inputs-dir", tmp_path, "--out", tmp_path / "out")
    assert r2.returncode != 0 and "only one of" in r2.stderr
    r3 = run("make-displays", "--out", tmp_path / "out")
    assert r3.returncode != 0 and "--archive" in r3.stderr


def test_inline_tables_spec_and_missing_sources(tmp_path):
    cfg = json.loads((displays.HERE / "inline_tables.json").read_text(encoding="utf-8"))
    assert set(cfg["tables"]) == {"tab:motivation", "tab:status"}
    assert len(cfg["tables"]["tab:motivation"]["checks"]) == 19
    assert len(cfg["tables"]["tab:status"]["checks"]) == 5
    r = run("verify-inline-tables", "--inputs-dir", tmp_path / "empty", "--out", tmp_path / "out")
    assert r.returncode == 3 and "missing" in r.stderr


def test_manuscript_readback_failure_fails(tmp_path):
    """Any manuscript readback row that is not PASS (or a table without rows or status) makes the run fail."""
    f = tmp_path / "r.tsv"
    f.write_text("id\tstatus\nA\tPASS\nB\tPASS\n")
    assert displays.readback_counts(f) == {"rows": 2, "PASS": 2, "not_PASS": 0, "ok": True}
    f.write_text("id\tstatus\nA\tPASS\nB\tFAIL\n")
    assert displays.readback_counts(f)["ok"] is False and displays.readback_counts(f)["not_PASS"] == 1
    f.write_text("id\tvalue\nA\t1\n")
    assert displays.readback_counts(f)["ok"] is False
    f.write_text("id\tstatus\n")
    assert displays.readback_counts(f)["ok"] is False


@pytest.mark.skipif(not FREESANS.is_file(), reason="GNU FreeFont TrueType files not installed")
def test_launcher_keeps_only_the_declared_font_files(tmp_path):
    files = {k: f"/usr/share/fonts/truetype/freefont/FreeSans{s}.ttf"
             for k, s in (("regular", ""), ("italic", "Oblique"), ("bold", "Bold"), ("bolditalic", "BoldOblique"))}
    (tmp_path / "style.json").write_text(json.dumps({"font": {"family": "FreeSans", "files": files}}), encoding="utf-8")
    (tmp_path / "probe.py").write_text(
        "from matplotlib import font_manager as fm\n"
        "for p in " + repr(list(files.values())) + ": fm.fontManager.addfont(p)\n"
        "print(sorted({f.fname for f in fm.fontManager.ttflist if f.name == 'FreeSans'}))\n"
        "print(fm.findfont(fm.FontProperties(family='FreeSans')))\n", encoding="utf-8")
    (tmp_path / "launch.py").write_text(displays.LAUNCHER, encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "MPLCONFIGDIR": str(tmp_path / "mpl"), "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, "-I", "-B", str(tmp_path / "launch.py"), str(tmp_path / "style.json"),
                        str(tmp_path / "probe.py")], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    names, found = r.stdout.splitlines()
    assert set(eval(names)) == set(files.values()) and found == files["regular"]


@pytest.mark.skipif(not os.environ.get("ELPA_ARCHIVE_ROOT"), reason="set ELPA_ARCHIVE_ROOT to a research archive checkout")
def test_regeneration_from_the_archive(tmp_path):
    out = tmp_path / "displays"
    r = run("make-displays", "--archive", os.environ["ELPA_ARCHIVE_ROOT"], "--out", out, "--manuscript-readback", "--strict")
    assert r.returncode == 0, r.stdout + r.stderr
    rec = json.loads((out / "DISPLAY_RECEIPT.json").read_text(encoding="utf-8"))
    assert rec["tables_and_figure_data_byte_equal"] and rec["figure_files_byte_equal"] and rec["plotted_readback_all_equal"]
    assert rec["data_tables_ok"] and rec["figure_bytes_ok"] and rec["environment_font_ok"] and rec["environment_matplotlib_matches_pin"]
    assert all(s["result"] for s in rec["structural_checks"])
    iout = tmp_path / "inline"
    ri = run("verify-inline-tables", "--archive", os.environ["ELPA_ARCHIVE_ROOT"], "--out", iout)
    assert ri.returncode == 0, ri.stdout + ri.stderr
    irec = json.loads((iout / "INLINE_TABLES_CHECK.json").read_text(encoding="utf-8"))
    assert irec["ok"] and irec["PASS"] == 24 and irec["FAIL"] == 0
