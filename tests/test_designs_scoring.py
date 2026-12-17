"""Designs (seeded streams, folds) and scoring identities on synthetic inputs."""

import numpy as np
import pytest

from eeg_label_auditing import designs as ds
from eeg_label_auditing import matched, scoring


def toy(n=40, runs=2, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    rec_run = np.repeat(np.arange(runs), n // runs)
    return y, rec_run, rng


def test_streams_reproducible_and_nested():
    y, rec_run, _ = toy()
    a = ds.label_runs(y, rec_run, 7)
    b = ds.label_runs(y, rec_run, 7)
    assert np.array_equal(a["flip"], b["flip"]) and np.array_equal(a["dose"], b["dose"])
    assert not a["flip"][0].any() and a["dose"][0] == 0.0
    irl = ds.irl_flips(y.size, 7, 20)
    q5 = a["flip"][np.isclose(a["dose"], 0.5)]
    assert np.array_equal(irl[:4], q5)                          # IRL rows extend the q = 0.5 refits
    keep = ds.select_refits(a, "0.05:10,0.5:2")
    assert keep[0] == 0 and keep.size == 13


def test_folds_trial_grouping():
    y, rec_run, _ = toy()
    trial, off, fold = ds.folds("G500", y, rec_run, 3)
    for t in np.unique(trial):
        assert np.unique(fold[trial == t]).size == 1            # trial-grouped: one fold per trial
    trial, off, fold = ds.folds("W500", y, rec_run, 3)
    assert any(np.unique(fold[trial == t]).size > 1 for t in np.unique(trial))
    assert np.array_equal(ds.stratified_folds(y, 5, np.random.default_rng(1)), ds.deal_folds(y, np.random.default_rng(1), 5))


def test_perm_labels_within_run():
    y, rec_run, _ = toy()
    z = ds.perm_labels(y, rec_run, 5, 1)
    for r in np.unique(rec_run):
        assert sorted(z[rec_run == r]) == sorted(y[rec_run == r])


def test_unit_scores_and_irl_identity():
    y, rec_run, rng = toy()
    trial = np.repeat(np.arange(y.size), 5)
    pred = rng.integers(0, 2, (6, trial.size)).astype(np.int8)
    S = scoring.unit_scores(pred, y, trial)
    assert S.shape == (6, y.size) and np.allclose(S[0], [(pred[0, trial == t] == y[t]).mean() for t in range(y.size)])
    B = rng.random((6, y.size)) < 0.5
    rho = matched.assigned_runs(S, B)
    assert np.allclose(rho, scoring.rho_runs(scoring.assigned_from_original(S, B)))
    assert np.allclose(rho, 2 * (scoring.assigned_from_original(S, B).mean(axis=1) - 0.5))


def test_recovery_capture_model_identity():
    ref, h = 0.7, 0.3
    a_cong, a_conf = h + (1 - h) * ref, (1 - h) * ref
    r = scoring.recovery(a_cong, a_conf, a_cong, 1e6, 1e6)
    assert r["MIX"] == pytest.approx(ref) and r["U0"] == pytest.approx(ref)
    assert a_conf <= ref <= a_cong


def test_label_free_reads_no_test_label():
    from eeg_label_auditing.workflows import label_free

    rng = np.random.default_rng(0)
    covs, rows = [], []
    for p in (1, 2):
        for s in (1, 2):
            for t in range(20):
                x = rng.standard_normal((3, 100)) * (1 + 0.5 * (t % 2) * (np.arange(3) == 0))[:, None]
                covs.append(x @ x.T / 100)
                rows.append((p, 1 + t % 2, s))
    r = np.asarray(rows)
    out = label_free.analyse({"participant": r[:, 0], "label": r[:, 1], "session": r[:, 2]}, np.stack(covs), flips=2)
    assert out["predictions_changed_by_flipping_test_labels"] == 0
    assert out["predictions_recomputed_under_flipped_test_labels"] == 2 * 2 * 2 * 2 * 20


def test_label_free_cohort_key(tmp_path):
    """--cohort writes the cohort label first (as in the historical aggregate); without it the output is unchanged."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from eeg_label_auditing.data import stores

    rng = np.random.default_rng(1)
    covs, rows = [], []
    for p in (1, 2):
        for s in (1, 2):
            for t in range(12):
                x = rng.standard_normal((3, 60)) * (1 + 0.5 * (t % 2) * (np.arange(3) == 0))[:, None]
                covs.append(x @ x.T / 60)
                rows.append((p, 1 + t % 2, s))
    r = np.asarray(rows)
    np.savez(tmp_path / stores.META, participant=r[:, 0], label=r[:, 1], session=r[:, 2])
    np.save(tmp_path / stores.COVS, np.stack(covs))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    outs = {}
    for name, extra in (("with", ["--cohort", "lee2019"]), ("without", [])):
        res = subprocess.run([sys.executable, "-m", "eeg_label_auditing", "label-free", "--store", str(tmp_path), "--flips", "2",
                              *extra, "--out", str(tmp_path / f"{name}.json")], capture_output=True, text=True, env=env)
        assert res.returncode == 0, res.stderr
        outs[name] = json.loads((tmp_path / f"{name}.json").read_text())
    assert list(outs["with"])[0] == "cohort" and outs["with"]["cohort"] == "lee2019"
    assert "cohort" not in outs["without"] and {k: v for k, v in outs["with"].items() if k != "cohort"} == outs["without"]
