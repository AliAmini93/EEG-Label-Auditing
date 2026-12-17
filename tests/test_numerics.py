"""Numerical profiles and grouped networks (CPU, tiny SYNTHETIC tensors, 2-3 epochs).

T1  float64: a grouped fit and one-at-a-time fits (M = 1) of the same models agree to 1e-8.
T2  float32, deterministic profile, one thread, fixed layout M = 7: changing the labels or the inputs of sibling slots
    leaves every target slot bit for bit unchanged; a repeat is bit-identical.
Positive control: a model with a planted cross-slot path (each slot's logits receive lam x the group mean) is detected
by the same comparison; the negative control (lam = 0) is not.
M1 vs grouped in float32 is measured and reported, never asserted equal: group shape can change the numerical path.
These tests say nothing about GPUs, other library versions or the archived jobs."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eeg_label_auditing import networks, numerics  # noqa: E402


@pytest.fixture(autouse=True)
def restore_torch_state():
    keep = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision(), torch.get_default_dtype())
    yield
    torch.set_num_threads(keep[0])
    torch.use_deterministic_algorithms(keep[1], warn_only=keep[2])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32 = keep[3:6]
    torch.backends.cuda.matmul.allow_tf32 = keep[6]
    torch.set_float32_matmul_precision(keep[7])
    torch.set_default_dtype(keep[8])


def data(n=60, C=4, T=128, seed=3, dtype=np.float32):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    x = rng.standard_normal((n, C, T))
    x[y == 1, 0] *= 1.6
    return y, x.astype(dtype)


def layout(n, M):
    """M models: model m tests block m % 5 (12 rows) and trains on the other 48."""
    blocks = np.arange(n).reshape(5, -1)
    test = np.stack([blocks[m % 5] for m in range(M)])
    rows = np.stack([np.setdiff1d(np.arange(n), blocks[m % 5]) for m in range(M)])
    return rows, test


def fit(cls, X, Y, rows, test, epochs=2, seed=11):
    out = networks.train_group_readouts(cls, X, Y, rows, test, seed, torch.device("cpu"), epochs, (epochs,))
    return out["score"][-1], out["pred_ep"]


# ------------------------------------------------------------------------------------------------------- profiles
def test_profile_flags_and_state_on_cpu():
    st = numerics.apply("deterministic_fp32", torch, "cpu")
    assert st["deterministic_algorithms"] and not st["deterministic_warn_only"] and st["cudnn_deterministic"]
    assert not st["cudnn_benchmark"] and not st["cudnn_allow_tf32"] and not st["matmul_allow_tf32"]
    assert st["num_threads"] == 1 and st["env"]["CUBLAS_WORKSPACE_CONFIG"] in (":4096:8", ":16:8")
    assert numerics.check("deterministic_fp32", st) == []
    hist = numerics.apply("historical", torch, "cpu")
    assert not hist["deterministic_algorithms"] and hist["cudnn_allow_tf32"] and not hist["matmul_allow_tf32"]
    assert numerics.check("deterministic_fp32", hist)              # a historical state is not the deterministic profile


def test_check_reports_every_mismatch():
    st = numerics.apply("deterministic_fp32", torch, "cpu")
    bad = numerics.check("deterministic_fp32", {**st, "cudnn_allow_tf32": True, "deterministic_warn_only": True})
    assert len(bad) == 2 and any("cudnn_allow_tf32" in b for b in bad)


def test_non_deterministic_cublas_setting_is_refused(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    with pytest.raises(numerics.NumericsError):
        numerics.prepare("deterministic_fp32")
    with pytest.raises(numerics.NumericsError):
        numerics.prepare("no-such-profile")


def test_device_choice_is_explicit(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(numerics.NumericsError):
        numerics.select_device(torch, "cuda")
    dev, why = numerics.select_device(torch, "auto")
    assert dev.type == "cpu" and "not available" in why
    with pytest.raises(numerics.NumericsError):
        numerics.select_device(torch, "tpu")


def test_group_layout_receipt():
    jobs = [(k, r) for k in range(5) for r in range(22)]
    lay = numerics.group_layout(jobs, 55)
    assert lay["group_sizes"] == [55, 55] and lay["models"] == 110 and lay["slots"][1][0] == [2, 11]
    assert numerics.group_layout(jobs, 110)["sha256"] != lay["sha256"]
    with pytest.raises(ValueError):
        numerics.group_layout(jobs, 0)


# ------------------------------------------------------------------------------------- T1: float64, M = 1 vs grouped
@pytest.mark.parametrize("name", ["EEGNet", "Shallow"])
def test_t1_float64_grouped_equals_one_at_a_time(name):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    y, x = data(dtype=np.float64)
    X = torch.as_tensor(x)
    M = 5
    rows, test = layout(y.size, M)
    rng = np.random.default_rng(9)
    lab = np.stack([np.where(rng.random(y.size) < 0.2, 1 - y, y) for _ in range(M)]).astype(np.int64)
    cls = networks.MODELS[name]

    def logits(Y, r, te):                       # train_group_labels + predict_rows keep float64 (no float32 cast)
        model = networks.train_group_labels(cls, X, torch.as_tensor(Y), r, 11, "cpu", epochs=3)
        return networks.predict_rows(model, X, te).numpy()

    grouped = logits(lab, rows, test)
    single = np.concatenate([logits(lab[m:m + 1], rows[m:m + 1], test[m:m + 1]) for m in range(M)])
    assert grouped.dtype == np.float64
    d = float(np.abs(grouped - single).max())
    assert d <= 1e-8, d


# ----------------------------------------------------- T2: fixed layout, sibling changes, repeat (deterministic profile)
class Planted(networks.GroupShallow):
    """POSITIVE CONTROL ONLY: each slot's logits receive LAM x the mean logits of the group (a cross-slot path)."""
    LAM = 0.0

    def forward(self, x, masks=None, pair_of=None):
        out = super().forward(x, masks, pair_of)
        return out + self.LAM * out.mean(dim=1, keepdim=True)


def arms(y, x, M=7):
    """Inputs of arms A (baseline), B (one label of sibling 1 flipped), C (siblings: other labels), D (siblings read
    other inputs through an appended copy of the store). Targets: slots 0, 3, 6."""
    n = y.size
    rows, test = layout(n, M)
    lab = np.tile(y, (M, 1)).astype(np.int64)
    tg, sib = [0, 3, 6], [1, 2, 4, 5]
    out = {"A": (x, lab, rows, test)}
    b = lab.copy()
    b[1, rows[1, 0]] = 1 - b[1, rows[1, 0]]
    out["B"] = (x, b, rows, test)
    c = lab.copy()
    rng = np.random.default_rng(4)
    for s in sib:
        c[s] = rng.integers(0, 2, n)
    out["C"] = (x, c, rows, test)
    alt = (2.5 * x[np.random.default_rng(5).permutation(n)]).astype(x.dtype)
    xd, ld = np.concatenate([x, alt]), np.concatenate([lab, lab], axis=1)
    rd, td = rows.copy(), test.copy()
    rd[sib], td[sib] = rd[sib] + n, td[sib] + n
    out["D"] = (xd, ld, rd, td)
    return out, tg


def run_arm(cls, a):
    x, lab, rows, test = a
    return fit(cls, torch.as_tensor(x), torch.as_tensor(lab), rows, test, epochs=3)


@pytest.mark.parametrize("name", ["EEGNet", "Shallow"])
def test_t2_sibling_changes_leave_targets_bitwise_unchanged(name):
    numerics.apply("deterministic_fp32", torch, "cpu")
    y, x = data()
    A, tg = arms(y, x)
    cls = networks.MODELS[name]
    sa, pa = run_arm(cls, A["A"])
    s2, p2 = run_arm(cls, A["A"])
    assert np.array_equal(sa, s2) and np.array_equal(pa, p2)                     # repeat at a fixed shape
    for arm in ("B", "C", "D"):
        sx, px = run_arm(cls, A[arm])
        assert np.array_equal(sa[tg], sx[tg]), arm
        assert np.array_equal(pa[:, tg], px[:, tg]), arm
    sb, _ = run_arm(cls, A["B"])
    assert not np.array_equal(sa[1], sb[1])                                       # the intervention reached sibling 1


@pytest.mark.parametrize("lam,detected", [(1e-3, True), (0.0, False)])
def test_positive_and_negative_control(lam, detected):
    numerics.apply("deterministic_fp32", torch, "cpu")
    y, x = data()
    A, tg = arms(y, x)
    Planted.LAM = lam
    try:
        sa, _ = run_arm(Planted, A["A"])
        diffs = [float(np.abs(sa[tg] - run_arm(Planted, A[arm])[0][tg]).max()) for arm in ("B", "C", "D")]
    finally:
        Planted.LAM = 0.0
    assert (max(diffs) > 0.0) is detected, diffs


@pytest.mark.parametrize("name", ["EEGNet", "Shallow"])
def test_m1_versus_grouped_float32_is_measured_not_assumed(name, record_property):
    numerics.apply("deterministic_fp32", torch, "cpu")
    y, x = data()
    X = torch.as_tensor(x)
    rows, test = layout(y.size, 5)
    lab = torch.as_tensor(np.tile(y, (5, 1)).astype(np.int64))
    g, _ = fit(networks.MODELS[name], X, lab, rows, test)
    s = np.stack([fit(networks.MODELS[name], X, lab[m:m + 1], rows[m:m + 1], test[m:m + 1])[0][0] for m in range(5)])
    d = float(np.abs(g - s).max())
    record_property("max_abs_score_difference_M1_vs_M5_float32", d)
    assert np.isfinite(d)


def test_parameter_records_before_profiles(tmp_path):
    """A record without "numerics" (written before the profiles existed) counts as historical, never as anything else."""
    import json

    from eeg_label_auditing import units

    old = {"workflow": "refits-network", "max_group": 80}
    (tmp_path / "RUN_PARAMS.json").write_text(json.dumps(old))
    units.lock_params(tmp_path, {**old, "numerics": "historical"})                    # resumable as historical
    try:
        units.lock_params(tmp_path, {**old, "numerics": "deterministic_fp32"})
    except SystemExit as e:
        assert "numerics" in str(e)
    else:
        raise AssertionError("an old folder was accepted for the deterministic profile")
    assert units.params_diff(old, {**old, "numerics": "historical"}) == []
    assert units.params_diff({**old, "max_group": 110}, {**old, "numerics": "historical"}, ignore=("max_group",)) == []
    assert units.params_diff(None, old) == ["<no parameter record>"]


def test_matched_network_refuses_units_with_other_parameters(tmp_path):
    """matched-network stops instead of silently retraining a unit written with other settings."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    import pytest

    pytest.importorskip("torch")
    from eeg_label_auditing.workflows import synthetic

    synthetic.make_store(tmp_path / "store", participants=1, trials=20)
    (tmp_path / "out").mkdir()
    meta = {"params": {"arms": "ld10", "nets": ["EEGNet"], "numerics": "historical"}}
    np.savez(tmp_path / "out" / "unit_001.npz", y=np.zeros(20, np.int8), __meta__=np.array(json.dumps(meta)))
    (tmp_path / "refits").mkdir()
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PYTHONDONTWRITEBYTECODE": "1",
           "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-m", "eeg_label_auditing", "matched-network", "--store", str(tmp_path / "store"),
                        "--refits", str(tmp_path / "refits"), "--out", str(tmp_path / "out"), "--device", "cpu"],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "written with other parameters" in r.stderr, r.stderr
    assert json.loads(str(np.load(tmp_path / "out" / "unit_001.npz")["__meta__"]))["params"]["arms"] == "ld10"   # untouched
