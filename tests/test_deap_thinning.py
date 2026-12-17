"""DEAP decomposition, LOTO reference, thinning and C2S fold-coupling workflows on SYNTHETIC units."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from eeg_label_auditing import segment
from eeg_label_auditing.workflows import deap_decomposition as dd, thinning as th

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}


def _make_synthetic_units(tmp_path: Path, n_part: int = 3, n_trials: int = 20, n_seg: int = 6, runs: int = 3):
    dirs = {k: tmp_path / k for k in ("ref", "a03", "dg", "f", "x1", "x2", "a03s", "fs", "loto")}
    for d in dirs.values():
        d.mkdir(parents=True)
    rng = np.random.default_rng(123)
    n_rows = n_trials * n_seg
    for pid in range(1, n_part + 1):
        y = np.tile([0, 1], n_trials // 2).astype(np.int64)
        trial = np.repeat(np.arange(n_trials), n_seg).astype(np.int64)
        fold_dg = (trial % 5).astype(np.int64)
        fold_dw = (np.arange(n_rows) % 5).astype(np.int64)
        d_a03 = dd.stratified_thin_draws(y, trial, pid, runs=runs, n_seg=n_seg)
        d_f = dd.foldstrat_thin_draws(y, trial, fold_dg, pid, runs=runs, n_seg=n_seg)

        flip = np.zeros((2, n_trials), dtype=bool)
        flip[1, ::5] = True
        ref = {"y": y, "dose": np.array([0.0, 0.1]), "flip": flip,
               "DG__trial": trial, "DG__fold": fold_dg, "DW__trial": trial, "DW__fold": fold_dw}
        for net in ("EEGNet", "Shallow"):
            p_dg = np.tile(y[trial], (2, 1)).astype(np.int8)
            p_dg[0, rng.random(n_rows) < 0.3] ^= 1
            ref[f"DG__{net}__pred"] = p_dg
            ref[f"DW__{net}__pred"] = p_dg.copy()
        np.savez(dirs["ref"] / f"unit_{pid:03d}.npz", **ref)

        def save_thin(dst, tag, d_draw, pref=True):
            pre = f"{tag}__" if pref else ""
            obj = {f"{pre}y": y.astype(np.int8), f"{pre}unit": trial.astype(np.int32),
                   f"{pre}thin": d_draw["thin"], f"{pre}flip": d_draw["flip"],
                   f"{pre}keep": np.packbits(d_draw["keep"], axis=-1)}
            for net in ("EEGNet", "Shallow"):
                p = np.where(d_draw["keep"], rng.integers(0, 2, size=d_draw["keep"].shape), -1).astype(np.int8)
                obj[f"{pre}{net}__pred"] = p
            np.savez(dst / f"unit_{pid:03d}.npz", **obj)

        save_thin(dirs["a03"], "DW", d_a03, True)
        save_thin(dirs["dg"], "DG", d_a03, True)
        save_thin(dirs["f"], "DG", d_f, True)
        save_thin(dirs["x1"], "DW", d_a03, False)
        save_thin(dirs["x2"], "DG", d_f, False)
        save_thin(dirs["a03s"], "DW", d_a03, False)
        save_thin(dirs["fs"], "DG", d_f, False)
        loto = {"y": y.astype(np.int8), "unit": trial.astype(np.int32)}
        for net in ("EEGNet", "Shallow"):
            loto[f"{net}__pred"] = rng.integers(0, 2, size=(1, n_rows)).astype(np.int8)
        np.savez(dirs["loto"] / f"unit_{pid:03d}.npz", **loto)
    return dirs


def test_draws_and_loto_jobs():
    y = np.tile([0, 1], 20)
    trial = np.repeat(np.arange(40), 60)
    fl = segment.folds(y, 1)
    d1 = dd.stratified_thin_draws(y, trial, 1, runs=4, n_seg=60)
    assert d1["thin"].shape == (5, 40) and not d1["thin"][0].any() and d1["keep"][0].all()
    assert np.all(d1["thin"][1:].sum(axis=1) == 10)
    d2 = dd.foldstrat_thin_draws(y, trial, fl["DG"], 1, runs=4, n_seg=60)
    assert d2["keep"].shape == (5, 2400)
    jobs, tr, te = dd.loto_jobs(y, trial, 1)
    assert len(jobs) == 40 and all(tr[t].size == 1920 and te[t].size == 60 for t in range(40))


def test_decompose_loto_thinning_c2s_analyses(tmp_path):
    dirs = _make_synthetic_units(tmp_path)
    dec = dd.analyse_decomposition(dirs["ref"], dirs["a03"], dirs["f"], dirs["x1"], dirs["x2"], dirs["a03s"], dirs["fs"])
    assert dec["checks"] == {"participants": 3, "draws_identical": 3, "scored_rows_identical_pairs": 6}
    assert abs(dec["networks"]["EEGNet"]["identity_residual"]["mean"]) < 1e-12
    assert set(dec["holm_EEGNet_R_D1_D2_greater"]) == {"R", "D1", "D2"}

    lo = dd.analyse_loto(dirs["loto"], dirs["ref"], dirs["x1"], dirs["x2"])
    assert lo["checks"] == {"participants": 3, "all_rows_scored_both": 3, "labels_identical": 3}

    ta = th.analyse_thinning("deap", [dirs["a03"]], swap_dirs=[dirs["ref"]], swap_dose=0.1)
    assert "DW|EEGNet" in ta["cells"] and "DW|Shallow" in ta["cells"]

    ctl = th.analyse_c2s_control(dirs["ref"], dirs["a03"], dirs["dg"])
    assert ctl["n_participants"] == 3 and "C1_DG_thin_minus_ref" in ctl["networks"]["EEGNet"]

    fc = th.analyse_c2s_fold_coupling(dirs["ref"], dirs["a03"], dirs["dg"], dirs["f"])
    assert fc["n_participants"] == 3 and "F4_DW_minus_F" in fc["networks"]["EEGNet"]
