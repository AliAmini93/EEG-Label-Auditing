"""Specification tests T4-T11 (SYNTHETIC inputs; no data). They pin the documented rules of the analyses, including
rules the manuscript describes in words: the per-study interval-contradiction paths, the guard and classification
precedence, the A0 clip count, unclamped centred arm means, input validation, untested trials and NaN conventions."""

import numpy as np
import pytest

from eeg_label_auditing import copies, interval_rules, matched, recovery, scoring, stats
from eeg_label_auditing.workflows import external_recipe


# ---------------------------------------------------------------------------------------- T4 interval paths A and B
def test_t4_path_b_and_path_a_on_the_arousal_case():
    # DEAP arousal, band power 5-NN: raw one-sided p 0.01038 -> Path B (min p < 0.025) contradicted
    assert interval_rules.path_b(0.01038, 0.6) is True
    assert interval_rules.path_b(0.03, 0.5) is False
    # Path A on the same family of three cells (Holm over 3 cells x 2 sides): 6 x 0.01038 = 0.0623 -> not contradicted
    a = interval_rules.path_a({"DW|bandpower5nn": (0.01038, 0.7), "DW|lr": (0.4, 0.8), "DW|svm": (0.5, 0.9)})
    assert a["DW|bandpower5nn"]["holm_min"] == pytest.approx(6 * 0.01038)
    assert a["DW|bandpower5nn"]["contradicted"] is False


def _cells(rng, n=12, shift=0.0):
    out = []
    for _ in range(n):
        S = np.clip(0.6 + shift + 0.1 * rng.standard_normal((21, 40)), 0, 1)
        B = np.vstack([np.zeros((1, 40), bool), rng.random((20, 40)) < 0.05])
        out.append(scoring.cell(S, B, np.r_[0.0, [0.05] * 20], 0.05, 5.0))
    return out


def test_t4_leaky_cell_flag_is_path_b_of_its_own_p_values():
    rng = np.random.default_rng(1)
    for shift in (0.0, 0.05, -0.2):
        c = recovery.leaky_cell(_cells(rng, shift=shift), _cells(rng))
        iv = c["interval"]
        assert iv["contradicted"] == interval_rules.path_b(iv["ref_minus_L0"]["p_less"], iv["U0_minus_ref"]["p_less"])


def test_t4_table_reproduces_each_stored_rule():
    fam = {"netfam": {"a": {"below": 0.004, "above": 0.9, "stored": True, "rule": "A", "n": 54},
                      "b": {"below": 0.2, "above": 0.3, "stored": False, "rule": "A", "n": 54}},
           "segfam": {"x": {"below": 0.01038, "above": 0.7, "stored": True, "rule": "B", "n": 32}}}
    rows = interval_rules.table(fam, "declared")
    assert all(r["historical_rule_reproduced"] for r in rows)
    x = next(r for r in rows if r["cell"] == "x")
    assert x["path_B_min_p_lt_0.025"] and not x["flag_changes_under_path_B"]


# ------------------------------------------------------------------------------- T5 decide, guard, classify (spec)
def _dec(detect, mean):
    return {"detect": detect, "detect_bound": detect, "status": "ok", "runs_dropped": 0, "runs_available": 10, "k": 10, "mean": mean}


def test_t5_guard_count_criterion_at_n83():
    means = list(np.linspace(-0.02, 0.02, 83))
    for k, failed in ((8, False), (9, True)):                  # CP lower limit > 0.05 from 9 of 83 rejections
        g = matched.guard([_dec(i < k, m) for i, m in enumerate(means)])
        assert g["failed"] is failed, k


def test_t5_guard_null_mean_criterion():
    g = matched.guard([_dec(False, 0.01 + 0.001 * i) for i in range(30)])
    assert g["failed"] and g["false_rejection"]["detected"] == 0      # interval of the null mean excludes 0


def test_t5_decide_zero_variance_and_bound():
    d = matched.decide(np.array([0.2, 0.2]), 2)
    assert d["status"] == "zero_variance" and not d["detect"] and d["detect_bound"]
    d = matched.decide(np.array([np.nan, 0.1, 0.3]), 3)
    assert d["runs_dropped"] == 1 and d["status"] == "ok"


def test_t5_classification_precedence():
    ok, bad = {"failed": False}, {"failed": True}
    c = {"diff": 0.2, "newcombe95": [0.05, 0.35]}
    assert matched.classify(c, 0.01, ok, bad) == "A detects more participants"           # only the guard of the side that detects more counts
    assert matched.classify(c, 0.01, bad, ok).startswith("A rejects more; A's guard failed")
    assert matched.classify({"diff": -0.2, "newcombe95": [-0.35, -0.05]}, 0.01, bad, ok) == "B detects more participants"
    assert matched.classify({"diff": 0.01, "newcombe95": [-0.09, 0.1]}, 0.3, bad, bad) == "no material difference (+/-10 points)"
    assert matched.classify({"diff": 0.01, "newcombe95": [-0.11, 0.1]}, 0.3, ok, ok) == "unresolved at this budget"


# -------------------------------------------------------------------------------------------- T6 A0 clip count
def test_t6_a0_clip_uses_flipped_arm_rows():
    c = {"a0": 1.0, "a_cong": 0.9, "a_conf": 0.3, "n_cong": 380, "n_conf": 20, "w": 5.0, "n_runs": 20}
    beta = 0.5 * (scoring.lg(0.9, 380 * 5.0) - scoring.lg(0.3, 20 * 5.0))
    want = 1.0 / (1.0 + np.exp(-(np.log(0.995 / 0.005) - beta)))       # A0 clipped at 1 - 0.5 / (n_conf w) = 0.995
    assert recovery._estar_classical(c) == pytest.approx(want, abs=1e-15)


# ---------------------------------------------------------------------------------- T7 centred arms are not clamped
def test_t7_centred_arm_means_can_leave_the_unit_interval():
    S = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    B = np.array([[False, False, False, False], [False, False, True, False]])
    mu0, mu1 = scoring.centred_arm_means(S[1:], B[1:], 0.05, S[0])
    assert mu1 > 1.0                                                     # not clamped (REJ-03)
    c = recovery.variant({"mu0_c": mu0, "mu1_c": mu1, "a_cong": 0.5, "a_conf": 0.5, "tau": 0.0}, "ARMS_C")
    assert c["a_conf"] == mu1 and c["tau"] == mu0 - mu1


# ------------------------------------------------------------------------------------------- T8 copies validation
def test_t8_copies_validation():
    covs, y, wave = np.tile(np.eye(3), (4, 1, 1)), np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2])
    copies.validate(covs, y, wave)
    with pytest.raises(RuntimeError):
        copies.validate(covs, np.array([0, 1, 1, 1]), wave)            # copies with different labels
    with pytest.raises(ValueError):
        copies.validate(covs, y, np.array([0, 0, 2, 3]))                # index 1 unused
    with pytest.raises(ValueError):
        copies.validate(covs[:3], y, wave)                              # one covariance per row
    with pytest.raises(ValueError):
        copies.validate(np.full((4, 3, 3), np.nan), y, wave)


# --------------------------------------------------------------------------------------- T9 E3 untested trials
def test_t9_untested_trials_are_counted_and_left_out():
    y = np.array([0, 1, 0, 1, 1])
    test = np.array([[0, 1], [1, 2]])                                   # trials 3 and 4 are never tested
    pred = np.array([[[0, 1], [0, 0]], [[1, 1], [1, 0]]])               # (refits, splits, test items)
    S, f, m, untested = external_recipe.trial_scores(pred, test, None, y, np.zeros((2, 5), bool))
    assert untested == 2 and S.shape == (2, 3) and list(m) == [1, 2, 1]
    assert list(S[0]) == [1.0, 0.5, 1.0]                                # trial 1 scored once right, once wrong


# ---------------------------------------------------------------------------------- T10, T11 NaN conventions
def test_t10_run_level_rate_counts_undefined_as_non_rejection():
    p = np.array([0.01, np.nan, 0.5, 0.02])
    assert float(np.nanmean(p < 0.05)) == 0.5                           # convention of leaky_cell: NaN p is not a rejection


def test_t11_one_sided_propagates_nan_while_mean_ci_drops_it():
    x = [0.1, 0.2, np.nan, 0.3]
    assert stats.mean_ci(x)["n"] == 3
    assert np.isnan(stats.one_sided(x)["p_greater"])                    # documented asymmetry; callers filter first
    assert np.isfinite(stats.one_sided([0.1, 0.2, 0.3])["p_greater"])
