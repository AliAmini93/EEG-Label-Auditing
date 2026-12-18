"""Sensitivity analyses RA-3 to RA-6 on SYNTHETIC units and records (no data). RA-7 needs the archive (see VALIDATION)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eeg_label_auditing import ra, recovery, scoring

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}


def run(*args):
    return subprocess.run([sys.executable, "-m", "eeg_label_auditing", *map(str, args)], capture_output=True, text=True, env=ENV)


def copies_unit(pid: int, copies: np.ndarray, leak: float, rng) -> dict:
    """Synthetic HS-Stroke-like unit: waveforms with 1..3 identical rows, waveform flips from the historical stream."""
    W = copies.size
    wave = np.repeat(np.arange(W), copies)
    yw = rng.integers(0, 2, W)
    y = yw[wave]
    dose = np.array([0.0] + [0.05] * 20 + [0.5] * 2)
    Bw = np.concatenate([np.zeros((1, W), dtype=bool)] + [np.random.default_rng([ra.FLIP_STREAM_HS, pid, 1, int(round(q * 100))]).random((k, W)) < q
                                                          for q, k in ((0.05, 20), (0.5, 2))])
    B = Bw[:, wave]
    lab = np.where(B, 1 - y[None], y[None])
    fold = rng.integers(0, 5, W)[wave]
    u = {"y": y.astype(np.int8), "dose": dose, "wave": wave.astype(np.int32), "flip__waveform": B,
         "copies_of_row": copies[wave].astype(np.int16), "HG__fold": fold.astype(np.int8)}
    for tag, lk in (("HR", leak), ("HG", 0.0)):
        for d in ("TSLR", "TSSVM"):
            truth = np.where(rng.random(W) < 0.7, yw, 1 - yw)[wave]                  # same prediction for all copies of a waveform
            pred = np.tile(truth, (dose.size, 1))
            follow = (rng.random((dose.size, W)) < lk)[:, wave]
            u[f"{tag}__waveform__{d}__pred"] = np.where(follow, lab, pred).astype(np.int8)
    return u


def write_units(d: Path, units: dict):
    d.mkdir(parents=True)
    for pid, u in units.items():
        np.savez_compressed(d / f"unit_{pid:03d}.npz", **u)


def test_waveform_weighting_equals_row_weighting_without_copies(tmp_path):
    rng = np.random.default_rng(3)
    us = {p: copies_unit(p, np.ones(30, dtype=int), 0.3, rng) for p in range(1, 9)}          # negative control: no copies
    pw = [ra.waveform_participant(u, p) for p, u in us.items()]
    assert all(all(p["checks"].values()) for p in pw) and all(p["D_eff"] == 1.0 for p in pw)
    for p in pw:
        for k in p["row"]:
            for f in ("tau", "a0", "RR", "HTc", "HT", "a_cong", "a_conf"):
                assert p["row"][k][f] == pytest.approx(p["wave"][k][f], abs=1e-12, nan_ok=True)
    rows, mat, summary = ra.copies_weighting(pw)
    shifts = [r for r in mat if "shift_pp" in r and not r["quantity"].startswith("E* error [W]")]
    assert max(abs(r["shift_pp"]) for r in shifts) < 1e-9


def test_waveform_weighting_with_copies_cli(tmp_path):
    rng = np.random.default_rng(5)
    us = {p: copies_unit(p, rng.integers(1, 4, 30), 0.3, rng) for p in range(1, 9)}
    write_units(tmp_path / "u", us)
    r = run("waveform-weighting", "--units", tmp_path / "u", "--check-flip-stream", "--out", tmp_path / "o")
    assert r.returncode == 0, r.stderr
    s = json.loads((tmp_path / "o" / "RA3_summary.json").read_text())
    assert s["participants"] == 8 and s["kish_design_effect_D_eff"]["min"] > 1.0
    assert s["waveform_grouping_checks"]["flips_equal_regenerated_stream"] == 8
    assert len(s["empirical_run_to_run_variance_ratio_row_over_waveform"]) == 12
    assert set(s["A0_clip_active_historical_rows"]) == {"TSLR", "TSSVM"}
    assert len(s["A0_clip_active_participants"]) == 6
    us[1]["flip__waveform"] = us[1]["flip__waveform"].copy()
    us[1]["flip__waveform"][1, 0] = ~us[1]["flip__waveform"][1, 0]                            # breaks the copy grouping
    assert not ra.waveform_participant(us[1], 1)["checks"]["flips_constant_within_waveform"]


def test_a0_clip_count():
    c = {"a_cong": 0.9, "a_conf": 0.4, "a0": 1.0, "n_cong": 200, "n_conf": 10, "n_runs": 20, "w": 1.0, "tau": 0.5, "se_tau": 0.1}
    assert recovery.A0_CLIP == "n_conf"
    base = recovery._estar_classical(c)
    try:
        recovery.A0_CLIP = "n0"
        assert recovery.a0_rows(c) == 10.5 and recovery._estar_classical(c) != base       # A0 = 1 is clipped at 0.5 / rows
        assert recovery._network_est(c)["E_star"] == recovery._estar_classical(c)
    finally:
        recovery.A0_CLIP = "n_conf"
    c["a0"] = 0.7                                                                             # clip inactive: no change
    e = recovery._estar_classical(c)
    recovery.A0_CLIP = "n0"
    try:
        assert recovery._estar_classical(c) == e
    finally:
        recovery.A0_CLIP = "n_conf"
    assert scoring.recovery(0.9, 0.4, 0.7, 200, 10)["E_star"] == scoring.recovery(0.9, 0.4, 0.7, 200, 10, 10)["E_star"]


def _cell(rr, p, dropped=0):
    return {"rr_runs": np.asarray(rr, dtype=float), "p_run": p, "n_runs": len(rr), "runs_dropped_empty_arm": dropped, "tau": float(np.mean(rr))}


def test_census_counts():
    cells = [_cell([0.5, 0.5, 0.5], float("nan")), _cell([0.2, 0.3, 0.1], 0.01, dropped=1), _cell([0.0, 1e-14, 0.0], 0.2),
             _cell([0.3], float("nan"))]
    assert np.std([0.1, 0.1, 0.1], ddof=1) > 0                                              # why the 1e-12 count exists
    r = ra.census_cells("synthetic", "x", cells)
    assert (r["n_zero_var_exact"], r["n_zero_var_1e12"], r["n_too_few_runs"], r["n_nan_p"], r["n_empty_arm_runs"]) == (1, 2, 1, 2, 1)
    assert r["rate_incl_undefined"] == 0.25 and r["rate_excl_undefined"] == 0.5               # NaN as non-rejection vs excluded
    assert ra.census_summary([r])["cells_where_excluding_undefined_changes_rate"] == 1


def test_parity_strata_partition():
    rng = np.random.default_rng(1)
    rec = {}
    for tag in ("G500", "N2000"):
        for n in ("EEGNet", "Shallow"):
            for arm in ("LD", "IRL"):
                rec[tag, n, arm] = [{"mg": 110 if i < 3 else 55, "same": int(rng.integers(90, 101)), "size": 100,
                                     "diff": rng.normal(0, 1e-3, 2).tolist()} for i in range(7)]
    rows = ra.parity_strata(rec, {"pooled": lambda m: True, "110": lambda m: m == 110, "55": lambda m: m == 55})
    get = {(r["stratum"], r["route"], r["network"], r["arm"]): r for r in rows}
    for tag in ("G500", "N2000"):
        for n in ("EEGNet", "Shallow"):
            for arm in ("LD", "IRL", "LD+IRL"):
                a, b, c = (get[s, tag, n, arm] for s in ("pooled", "110", "55"))
                assert a["participants"] == b["participants"] + c["participants"] == 7
                assert a["predictions_identical"] == b["predictions_identical"] + c["predictions_identical"]
            assert get["pooled", tag, n, "LD+IRL"]["refits"] == 28


def test_changed_verdicts_and_estar_shifts():
    a = {"x": {"E_star": {"error": {"mean": -0.02, "lo": -0.03, "hi": -0.01, "n": 5}, "rule_ii": True}, "flag": False}}
    b = {"x": {"E_star": {"error": {"mean": 0.001, "lo": -0.01, "hi": 0.01, "n": 5}, "rule_ii": False}, "flag": False}}
    n, ch = ra.changed_verdicts(a, b)
    assert n == 2 and [c["path"] for c in ch] == ["/x/E_star/rule_ii"]
    s = ra.estar_shifts(a, b)
    assert len(s) == 1 and s[0]["sign_changes"] and s[0]["material_ge_0.25pp"]


def test_ra6_records_from_network_parity_units(tmp_path):
    """parity_network(records=...) on fabricated stored/new network units: agreement and max_group strata."""
    from eeg_label_auditing.workflows import matched_analyse as ma
    rng = np.random.default_rng(11)
    dose = np.array([0.0, 0.05, 0.05, 0.5, 0.5])
    for pid, mg in ((1, 110), (2, 55), (3, 55)):
        y = rng.integers(0, 2, 10)                                            # one label per trial; two windows per trial
        st = {"dose": dose, "flip": rng.random((5, 10)) < 0.3, "y": y.astype(np.int8)}
        new = {"y": y.astype(np.int8), "run_names": np.array(json.dumps(["R0", "LD1", "LD2", "IRL1", "IRL2"])),
               "__meta__": np.array(json.dumps({"params": {"max_group": mg}}))}
        for tag in ma.STORED_NET:
            st[f"{tag}__trial"] = np.repeat(np.arange(10), 2).astype(np.int16)
            for n in ("EEGNet", "Shallow"):
                p = rng.integers(0, 2, (5, 20)).astype(np.int8)
                q = p.copy()
                q[1, :pid] = 1 - q[1, :pid]                                   # pid predictions of LD1 differ
                st[f"{tag}__{n}__pred"], new[f"{tag}__{n}__pred"] = p, q
        for d, u in (("stored", st), ("new", new)):
            (tmp_path / d).mkdir(exist_ok=True)
            np.savez_compressed(tmp_path / d / f"unit_{pid:03d}.npz", **u)
    ma.DIRS.clear()
    ma.DIRS.update({"network_refits": [str(tmp_path / "stored")], "matched_network": [str(tmp_path / "new")]})
    try:
        rec = {}
        out = ma.parity_network(records=rec)
    finally:
        ma.DIRS.clear()
    assert out["participants"] == 3
    x = rec["G500", "EEGNet", "LD"]
    assert [r["mg"] for r in x] == [110, 55, 55] and [r["size"] - r["same"] for r in x] == [1, 2, 3]
    assert all(r["same"] == r["size"] for r in rec["G500", "EEGNet", "IRL"])
    rows = ra.parity_strata(rec, {"pooled": lambda m: True, "55": lambda m: m == 55})
    r = next(r for r in rows if (r["stratum"], r["route"], r["network"], r["arm"]) == ("pooled", "G500", "EEGNet", "LD+IRL"))
    assert r["predictions_identical"] == 3 * 80 - 6 and abs(r["agreement_pooled"] - out["cells"]["G500|EEGNet"]["agreement"]) < 1e-15
