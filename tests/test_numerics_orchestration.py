"""Numerical-repeatability orchestration: job matrix, layouts, gates and D1 analysis on SYNTHETIC units."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from eeg_label_auditing.workflows import numerics_orchestration as no

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def test_planned_matrix_and_layouts():
    rows = no.planned_matrix()
    assert len(rows) == 555
    assert rows[0]["stage"] == "D0-v2 F64"
    assert rows[-1]["stage"] == "real data, conditional DET55R"
    assert len(no.cpu_jobs()) == 36
    assert len(no.d0_jobs()) == 450
    assert len(no.train_jobs("rehearsal")) == 22
    assert len(no.train_jobs("bgate")) == 20
    assert len(no.train_jobs("d1")) == 20
    assert len(no.train_jobs("d1-cond")) == 6
    for name in ("M55", "MIX30", "HIST110", "HIST55"):
        keep, dup = no.scored_slots(name)
        assert len(keep) == 155
        if name.startswith("HIST"):
            assert len(dup) == 20
        assert len(no.layout_hash(name)) == 64


def test_rerun_dry_run_and_blanket_refusal(tmp_path):
    r = run("numerics-rerun", "--plan", "matrix", "--out", tmp_path / "m")
    assert r.returncode == 0 and "555 rows" in r.stdout
    assert (tmp_path / "m" / "PLANNED_JOB_MATRIX.tsv").is_file()

    r = run("numerics-rerun", "--plan", "d1", "--net", "EEGNet", "--out", tmp_path / "sel")
    assert r.returncode == 0 and "dry-run:" in r.stdout

    # Plan 'matrix' with --execute refused
    r = run("numerics-rerun", "--plan", "matrix", "--execute", "--out", tmp_path / "bad_m")
    assert r.returncode != 0 and "dry-run only" in r.stderr

    # Blanket execution without filter refused
    r = run("numerics-rerun", "--plan", "d1", "--execute", "--out", tmp_path / "bad")
    assert r.returncode != 0 and "refusing blanket execution" in r.stderr

    # Targeted synthetic probe execution on CPU (1 epoch, Shallow M=3)
    m3_idx = next(i for i, j in enumerate(no.cpu_jobs()) if j["net"] == "Shallow" and j["M"] == 3)
    r = run("numerics-rerun", "--plan", "d0-cpu", "--job-index", str(m3_idx), "--execute",
            "--device", "cpu", "--epochs", "1", "--trials", "20", "--out", tmp_path / "exec")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "exec" / "RERUN_RECEIPT.json").is_file()


def test_gates_and_d1_analyse_synthetic(tmp_path):
    d0 = {"failures": []}
    d0_path = tmp_path / "D0_SUMMARY.json"
    d0_path.write_text(json.dumps(d0))
    r = run("numerics-gates", "--d0-summary", d0_path, "--out", tmp_path / "GATES_fail.json")
    assert r.returncode == 0
    g_fail = json.loads((tmp_path / "GATES_fail.json").read_text())
    assert all(not v["eligible"] for v in g_fail["jobs"].values())

    # Synthetic 31-run D1 analysis (shared design across realizations)
    n_t = 40
    shared = {}
    for pid in (1, 2, 3):
        rng = np.random.default_rng(100 + pid)
        y = np.tile([0, 1], n_t // 2).astype(np.int64)
        trial = np.repeat(np.arange(n_t), 2).astype(np.int64)
        fold = (np.arange(2 * n_t) % 5).astype(np.int64)
        ld = rng.random((10, n_t)) < 0.05
        irl = rng.random((10, n_t)) < 0.5
        perm_z = np.stack([rng.permutation(y) for _ in range(10)])
        base = np.tile(y[trial], (31, 1)).astype(np.int8)
        base[1:, :] ^= (rng.random((30, 2 * n_t)) < 0.25).astype(np.int8)
        shared[pid] = (y, trial, fold, ld, irl, perm_z, base)
    for rz, flip_p in (("R0", 0.0), ("DEF55A", 0.02)):
        d = tmp_path / rz
        d.mkdir()
        for pid, (y, trial, fold, ld, irl, perm_z, base) in shared.items():
            pred = base.copy()
            if flip_p:
                pred ^= (np.random.default_rng(500 + pid).random(pred.shape) < flip_p).astype(np.int8)
            np.savez(d / f"unit_{pid:03d}.npz", y=y, ld_flip=ld, irl_flip=irl, perm_z=perm_z,
                     N2000__trial=trial, N2000__fold=fold, N2000__pred=pred,
                     G2000__trial=trial, G2000__fold=fold, G2000__pred=pred.copy())
    r = run("numerics-analyse", "--realization", f"R0={tmp_path / 'R0'}", f"DEF55A={tmp_path / 'DEF55A'}",
            "--net", "Shallow", "--group", "R480", "--n-boot", "200", "--out", tmp_path / "d1_out")
    assert r.returncode == 0, r.stderr
    s = json.loads((tmp_path / "d1_out" / "D1_SUMMARY.json").read_text())
    assert s["participants"] == 3 and s["prediction_pairs"] == 2
