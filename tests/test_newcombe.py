"""Tests of eeg_label_auditing.newcombe: Newcombe (1998) method 10 (default) and method 8 (legacy).

Code-only tests: no data file, no model, no simulation. The integer enumeration is a deterministic software-invariant
check over all 2x2 tables with n <= 40 and with n = 83; it estimates nothing.

Tolerances, declared before the first run and never relaxed:
  TOL_REF       = 1e-12  float64 result vs a separately written 50-digit Decimal reference (bisection roots;
                       written in the same workflow as the code, so not an independent check)
  TOL_IDENTITY  = 1e-12  algebraic identities whose float operation order differs (A/B swap, bounds)
  exact (0.0)          legacy reproduction of the first-analysis helper; method 10 == method 8 when no correction
                       applies; containment lo <= diff <= hi; method-10 interval contains the method-8 interval
  printed values       half a unit of the last printed digit (0.5e-4 for 4 decimals, 0.05 for "1.0" / "0.0")

Published values: Newcombe RG (1998) Statistics in Medicine 17:2635-2650, Table III (pp. 2641-2642), all 18 rows,
methods 8, 9 and 10.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import legacy_method8_reference as legacy  # noqa: E402

from eeg_label_auditing import newcombe as nm  # noqa: E402

TOL_REF = 1e-12
TOL_IDENTITY = 1e-12

# (e, f, g, h), method 8 (lo, hi), method 9 (lo, hi), method 10 (lo, hi), printed decimals per method (lo, hi)
# Decimals: "1.0" and "0.0*" are printed with one decimal; every other entry with four.
TABLE_III = [
    ((36, 12, 2, 0), (0.0569, 0.3404), (0.0407, 0.3522), (0.0569, 0.3404)),
    ((20, 12, 2, 16), (0.0618, 0.3242), (0.0520, 0.3329), (0.0562, 0.3292)),
    ((18, 12, 2, 18), (0.0618, 0.3239), (0.0520, 0.3327), (0.0562, 0.3290)),
    ((36, 14, 0, 0), (0.1528, 0.4167), (0.1360, 0.4271), (0.1528, 0.4167)),
    ((35, 14, 0, 1), (0.1573, 0.4149), (0.1435, 0.4249), (0.1461, 0.4175)),
    ((18, 14, 0, 18), (0.1504, 0.3910), (0.1410, 0.3989), (0.1441, 0.3963)),
    ((2, 97, 1, 0), (0.8721, 0.9854), (0.8589, 0.9887), (0.8721, 0.9854)),
    ((1, 97, 1, 1), (0.8737, 0.9850), (0.8610, 0.9885), (0.8736, 0.9850)),
    ((0, 29, 1, 0), (0.6666, 0.9882), (0.6189, 0.9965), (0.6666, 0.9882)),
    ((2, 98, 0, 0), (0.9178, 0.9945), (0.9064, 0.9965), (0.9178, 0.9945)),
    ((1, 98, 0, 1), (0.9174, 0.9916), (0.9063, 0.9933), (0.9171, 0.9916)),
    ((0, 30, 0, 0), (0.8395, 1.0), (0.8001, 1.0), (0.8395, 1.0)),
    ((54, 0, 0, 0), (-0.0664, 0.0664), (-0.0827, 0.0827), (-0.0664, 0.0664)),
    ((53, 0, 0, 1), (-0.0640, 0.0640), (-0.0758, 0.0758), (-0.0729, 0.0729)),
    ((30, 0, 0, 24), (-0.0074, 0.0074), (-0.0079, 0.0079), (-0.0358, 0.0358)),
    ((29, 0, 0, 25), (-0.0049, 0.0049), (-0.0053, 0.0053), (-0.0354, 0.0354)),
    ((28, 0, 0, 26), (-0.0025, 0.0025), (-0.0026, 0.0026), (-0.0352, 0.0352)),
    ((27, 0, 0, 27), (0.0, 0.0), (0.0, 0.0), (-0.0351, 0.0351)),
]
ONE_DECIMAL = {((0, 30, 0, 0), 8, 1), ((0, 30, 0, 0), 9, 1), ((0, 30, 0, 0), 10, 1),
               ((27, 0, 0, 27), 8, 0), ((27, 0, 0, 27), 8, 1), ((27, 0, 0, 27), 9, 0), ((27, 0, 0, 27), 9, 1)}
# The one printed entry that contradicts the paper's own rule (eh = 1 < fg = 97, so method 10 = method 8):
DOCUMENTED_SOURCE_DISCREPANCY = ((1, 97, 1, 1), 10, 0)


def printed_tol(cells, method, end):
    return 0.05 if (cells, method, end) in ONE_DECIMAL else 0.5e-4


# ================================================== separately written reference (Decimal; same workflow, not independent)
# newcombe_reference_decimal.py: written from the article text (bisection roots, 50 digits).
from newcombe_reference_decimal import newcombe_ref  # noqa: E402


def wilson_cc(x: int, n: int):
    """Continuity-corrected Wilson limits (used only to reproduce Table III method 9 as a negative control)."""
    z, p = nm.Z95, x / n
    lo = 0.0 if x == 0 else (2 * n * p + z * z - 1 - z * math.sqrt(z * z - 2 - 1 / n + 4 * p * (n * (1 - p) + 1))) / (2 * (n + z * z))
    hi = 1.0 if x == n else (2 * n * p + z * z + 1 + z * math.sqrt(z * z + 2 - 1 / n + 4 * p * (n * (1 - p) - 1))) / (2 * (n + z * z))
    return lo, hi


def method9_ref(e, f, g, h):
    n = e + f + g + h
    p2, p3 = (e + f) / n, (e + g) / n
    l2, u2 = wilson_cc(e + f, n)
    l3, u3 = wilson_cc(e + g, n)
    den = (e + f) * (g + h) * (e + g) * (f + h)
    phi = (e * h - f * g) / math.sqrt(den) if den > 0 else 0.0
    d = math.sqrt(max((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u3 - p3) + (u3 - p3) ** 2, 0.0))
    ep = math.sqrt(max((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p3 - l3) + (p3 - l3) ** 2, 0.0))
    return (f - g) / n - d, (f - g) / n + ep


# ============================================================================ published examples (Table III)
@pytest.mark.parametrize("row", TABLE_III, ids=[str(r[0]) for r in TABLE_III])
def test_table_iii_method8(row):
    cells, m8 = row[0], row[1]
    r = nm.interval(*cells, method=8)
    for end, key in enumerate(("lo", "hi")):
        assert abs(r[key] - m8[end]) <= printed_tol(cells, 8, end), (cells, key, r[key], m8[end])


@pytest.mark.parametrize("row", TABLE_III, ids=[str(r[0]) for r in TABLE_III])
def test_table_iii_legacy_helper_is_method8(row):
    """The unmodified legacy helper itself (not only this module) reproduces the printed method-8 limits.
    Most Table III totals lie outside the bitwise enumeration (n <= 40 and n = 83); rows (0, 29, 1, 0) and (0, 30, 0, 0)
    have n = 30 and are inside it. Every row is checked directly here."""
    cells, m8 = row[0], row[1]
    r = legacy.method8_legacy(*cells)
    for end, key in enumerate(("lo", "hi")):
        assert abs(r[key] - m8[end]) <= printed_tol(cells, 8, end), (cells, key, r[key], m8[end])


@pytest.mark.parametrize("row", TABLE_III, ids=[str(r[0]) for r in TABLE_III])
def test_table_iii_method10(row):
    cells, m10 = row[0], row[3]
    r = nm.method10(*cells)
    for end, key in enumerate(("lo", "hi")):
        if (cells, 10, end) == DOCUMENTED_SOURCE_DISCREPANCY:
            continue            # tested separately below; never absorbed by a wider tolerance
        assert abs(r[key] - m10[end]) <= printed_tol(cells, 10, end), (cells, key, r[key], m10[end])


def test_table_iii_documented_discrepancy_row_1_97_1_1():
    """Printed method-10 lower limit 0.8736 contradicts the paper's rule: eh - fg = 1 - 97 < 0, so method 10 must equal
    method 8, whose printed lower limit for the same row is 0.8737. The implementation follows the printed rule."""
    cells, m8, _, m10 = TABLE_III[7]
    assert cells == (1, 97, 1, 1)
    a, b, c, d = cells
    assert a * d - b * c < 0
    r8, r10 = nm.interval(*cells, method=8), nm.method10(*cells)
    assert r10["lo"] == r8["lo"] and r10["hi"] == r8["hi"]                      # rule: no correction
    assert abs(r10["lo"] - m8[0]) <= 0.5e-4                                     # agrees with printed method 8
    dev = abs(r10["lo"] - m10[0])
    assert 0.5e-4 < dev < 1e-4                                                  # recorded: 7.2e-5, not fitted
    assert abs(r10["hi"] - m10[1]) <= 0.5e-4


@pytest.mark.parametrize("row", TABLE_III, ids=[str(r[0]) for r in TABLE_III])
def test_method9_control_reproduces_table_iii(row):
    """Negative control: a continuity-corrected-Wilson implementation reproduces the printed method-9 rows, which
    confirms the column reading of Table III; the method-10 helper must NOT produce these values (below)."""
    cells, m9 = row[0], row[2]
    lo, hi = method9_ref(*cells)
    assert abs(lo - m9[0]) <= printed_tol(cells, 9, 0) and abs(hi - m9[1]) <= printed_tol(cells, 9, 1)


def test_no_accidental_method9():
    distinct = 0
    for cells, _, m9, m10 in TABLE_III:
        if max(abs(m9[0] - m10[0]), abs(m9[1] - m10[1])) <= 2 * 0.5e-4:
            continue
        distinct += 1
        r = nm.method10(*cells)
        assert max(abs(r["lo"] - m9[0]), abs(r["hi"] - m9[1])) > 0.5e-4, cells
    assert distinct == 18          # all 18 rows print method-9 limits distinct from method 10


# ============================================================================ Decimal reference
REF_CASES = [r[0] for r in TABLE_III] + [(1, 1, 7, 12), (0, 0, 0, 83), (83, 0, 0, 0), (0, 83, 0, 0), (0, 0, 83, 0),
                                         (40, 0, 0, 43), (10, 30, 1, 42), (3, 20, 2, 58), (1, 0, 0, 0), (0, 1, 0, 0)]


@pytest.mark.parametrize("cells", REF_CASES, ids=[str(c) for c in REF_CASES])
@pytest.mark.parametrize("method", [8, 10])
def test_matches_decimal_reference(cells, method):
    r = nm.interval(*cells, method=method)
    lo, hi, phi = newcombe_ref(*cells, method)
    assert abs(r["lo"] - lo) <= TOL_REF and abs(r["hi"] - hi) <= TOL_REF and abs(r["phi"] - phi) <= TOL_REF


def test_decimal_reference_small_enumeration():
    """All tables with 1 <= n <= 10 (1000 tables), both methods, against the Decimal reference."""
    worst = 0.0
    for n in range(1, 11):
        for a in range(n + 1):
            for b in range(n + 1 - a):
                for c in range(n + 1 - a - b):
                    d = n - a - b - c
                    for method in (8, 10):
                        r = nm.interval(a, b, c, d, method=method)
                        lo, hi, _ = newcombe_ref(a, b, c, d, method)
                        worst = max(worst, abs(r["lo"] - lo), abs(r["hi"] - hi))
    assert worst <= TOL_REF, worst


def test_method10_matches_decimal_reference_all_tables_n_le_30():
    """Method 10 (the reported interval) against the Decimal reference on every table with
    1 <= n <= 30 (46,375 tables), at the declared TOL_REF. The n <= 10 test above covers both methods."""
    worst = 0.0
    for n in range(1, 31):
        for a in range(n + 1):
            for b in range(n + 1 - a):
                for c in range(n + 1 - a - b):
                    d = n - a - b - c
                    r = nm.method10(a, b, c, d)
                    lo, hi, _ = newcombe_ref(a, b, c, d, 10)
                    worst = max(worst, abs(r["lo"] - lo), abs(r["hi"] - hi))
    assert worst <= TOL_REF, worst


@pytest.mark.parametrize("cells", [(14, 0, 0, 14), (15, 0, 0, 15)])
def test_legacy_method8_cancellation_at_phi_one_is_documented(cells):
    """A known floating-point behaviour of the legacy method-8 arithmetic, kept bitwise in
    this module's method-8 path. With phi = 1 and equal margins the radicand dl^2 - 2 dl du + du^2 should be 0 but
    rounds to a tiny positive number, giving limits of about +-1.9e-9 instead of 0 (the exact and Decimal value).
    It occurs for n <= 30 only at these two tables, affects none of the 232 stored intervals (n = 83 is odd) and
    cannot affect method 10 (phi < 1 after the correction). The test pins the behaviour; it does not hide it."""
    lg = legacy.method8_legacy(*cells)
    lo, hi, _ = newcombe_ref(*cells, 8)
    assert lo == 0 and hi == 0                                   # exact answer
    assert 0 < -lg["lo"] < 1e-8 and 0 < lg["hi"] < 1e-8          # legacy result: tiny, non-zero
    assert nm.interval(*cells, method=8)["lo"] == lg["lo"]       # module method 8 stays bitwise legacy
    r10 = nm.method10(*cells)
    lo10, hi10, _ = newcombe_ref(*cells, 10)
    assert abs(r10["lo"] - lo10) <= TOL_REF and abs(r10["hi"] - hi10) <= TOL_REF


# ============================================================================ enumeration invariants
def tables():
    for n in list(range(1, 41)) + [83]:
        for a in range(n + 1):
            for b in range(n + 1 - a):
                for c in range(n + 1 - a - b):
                    yield a, b, c, n - a - b - c


def enumerate_invariants() -> dict:
    """One pass over every table with n <= 40 and with n = 83; returns counters and worst deviations."""
    s = {"tables": 0, "strict_bound_breaches": 0, "worst_bound_excess": 0.0, "worst_swap": 0.0,
         "legacy_mismatch": 0, "uncorrected_mismatch": 0, "corrected_tables": 0, "nonfinite": 0,
         "containment_fail": 0, "nesting_fail": 0, "phi_out_of_range": 0, "phi_zero_marginal_fail": 0,
         "diff_vs_bc_worst": 0.0}
    for a, b, c, d in tables():
        s["tables"] += 1
        r10 = nm.method10(a, b, c, d)
        r8 = nm.interval(a, b, c, d, method=8)
        lg = legacy.method8_legacy(a, b, c, d)
        vals = (r10["lo"], r10["hi"], r10["diff"], r8["lo"], r8["hi"])
        if not all(math.isfinite(v) for v in vals):
            s["nonfinite"] += 1
            continue
        for v in (r10["lo"], r10["hi"]):
            ex = max(-1.0 - v, v - 1.0, 0.0)
            s["strict_bound_breaches"] += ex > 0.0
            s["worst_bound_excess"] = max(s["worst_bound_excess"], ex)
        if not (r10["lo"] <= r10["diff"] <= r10["hi"]):
            s["containment_fail"] += 1
        # legacy legacy helper == method 8 here, bitwise
        if (lg["lo"], lg["hi"], lg["diff"], lg["phi"]) != (r8["lo"], r8["hi"], r8["diff"], r8["phi"]):
            s["legacy_mismatch"] += 1
        n = a + b + c + d
        den = (a + b) * (c + d) * (a + c) * (b + d)
        if den == 0 and (r10["phi"] != 0.0 or r10["phi_correction_applied"]):
            s["phi_zero_marginal_fail"] += 1
        if not (-1.0 - TOL_IDENTITY <= r10["phi"] <= 1.0 + TOL_IDENTITY):
            s["phi_out_of_range"] += 1
        if den > 0 and a * d > b * c:
            s["corrected_tables"] += 1
            if not (r10["phi"] <= r8["phi"] and r10["lo"] <= r8["lo"] and r10["hi"] >= r8["hi"]):
                s["nesting_fail"] += 1
        elif (r10["lo"], r10["hi"], r10["phi"]) != (r8["lo"], r8["hi"], r8["phi"]):
            s["uncorrected_mismatch"] += 1
        sw = nm.method10(a, c, b, d)
        s["worst_swap"] = max(s["worst_swap"], abs(sw["diff"] + r10["diff"]), abs(sw["lo"] + r10["hi"]),
                              abs(sw["hi"] + r10["lo"]))
        s["diff_vs_bc_worst"] = max(s["diff_vs_bc_worst"], abs(r10["diff"] - (b - c) / n))
    return s


@pytest.fixture(scope="module")
def enumeration():
    return enumerate_invariants()


def test_enumeration_finite(enumeration):
    assert enumeration["tables"] == sum(math.comb(n + 3, 3) for n in range(1, 41)) + math.comb(86, 3)
    assert enumeration["nonfinite"] == 0


def test_enumeration_bounds(enumeration):
    assert enumeration["worst_bound_excess"] <= TOL_IDENTITY, enumeration["worst_bound_excess"]


def test_enumeration_contains_point_estimate(enumeration):
    assert enumeration["containment_fail"] == 0


def test_enumeration_swap_symmetry(enumeration):
    """Swapping A and B (b <-> c) negates the difference and swaps/negates the endpoints."""
    assert enumeration["worst_swap"] <= TOL_IDENTITY, enumeration["worst_swap"]


def test_enumeration_correction_only_for_positive_numerator(enumeration):
    """Method 10 == method 8 bitwise unless ad > bc with all marginals positive (correction never touches phi <= 0)."""
    assert enumeration["uncorrected_mismatch"] == 0
    assert enumeration["corrected_tables"] > 0


def test_enumeration_corrected_interval_contains_method8(enumeration):
    """Where the correction applies, phi does not increase and the method-10 interval contains the method-8 one."""
    assert enumeration["nesting_fail"] == 0


def test_enumeration_phi_range_and_zero_marginal(enumeration):
    assert enumeration["phi_out_of_range"] == 0 and enumeration["phi_zero_marginal_fail"] == 0


def test_enumeration_legacy_wrapper_bitwise(enumeration):
    """The legacy helper (via the legacy wrapper) equals this module's method 8 bitwise on every enumerated table."""
    assert enumeration["legacy_mismatch"] == 0


def test_enumeration_difference_definition(enumeration):
    """diff = (a+b)/n - (a+c)/n agrees with (b-c)/n to float rounding."""
    assert enumeration["diff_vs_bc_worst"] <= TOL_IDENTITY


# ============================================================================ degenerate cases and semantics
def test_negative_phi_kept():
    r = nm.method10(36, 12, 2, 0)
    assert r["phi"] < 0 and r["phi"] == r["phi_uncorrected"] and not r["phi_correction_applied"]


def test_single_zero_cell_positive_phi_is_corrected_not_zeroed():
    """(35,14,0,1): g = 0 but every marginal is positive; phi is corrected (0.218 -> 0.062), not set to 0."""
    r = nm.method10(35, 14, 0, 1)
    assert r["phi_correction_applied"] and not r["zero_marginal"]
    assert 0.0 < r["phi"] < r["phi_uncorrected"]
    assert math.isclose(r["phi"], (35 - 25) / math.sqrt(49 * 1 * 35 * 15), rel_tol=1e-15)


def test_correction_can_reach_zero():
    """(1,98,0,1): ad - bc = 1 <= n/2 = 50, so the corrected numerator is max(1 - 50, 0) = 0."""
    r = nm.method10(1, 98, 0, 1)
    assert r["phi_correction_applied"] and r["phi"] == 0.0 and r["phi_uncorrected"] > 0


def test_perfect_agreement_is_not_zero_width_under_method10():
    """(27,0,0,27): Newcombe p. 2642 criterion (iv)(c): methods 8 and 9, not 10, give a zero-width interval."""
    r8, r10 = nm.interval(27, 0, 0, 27, method=8), nm.method10(27, 0, 0, 27)
    assert r8["diff"] == 0.0 and abs(r8["lo"]) <= TOL_IDENTITY and abs(r8["hi"]) <= TOL_IDENTITY
    assert r10["lo"] < 0.0 < r10["hi"] and math.isclose(r10["lo"], -r10["hi"], abs_tol=TOL_IDENTITY)


@pytest.mark.parametrize("cells", [(0, 0, 0, 83), (83, 0, 0, 0), (0, 83, 0, 0), (0, 0, 83, 0), (5, 0, 0, 0)])
def test_zero_marginal_sets_phi_zero(cells):
    r = nm.method10(*cells)
    assert r["zero_marginal"] and r["phi"] == 0.0 and not r["phi_correction_applied"]
    assert math.isfinite(r["lo"]) and math.isfinite(r["hi"])


def test_extreme_differences_are_one_sided():
    r = nm.method10(0, 83, 0, 0)
    assert r["diff"] == 1.0 and r["hi"] == pytest.approx(1.0, abs=TOL_IDENTITY) and r["lo"] < 1.0
    r = nm.method10(0, 0, 83, 0)
    assert r["diff"] == -1.0 and r["lo"] == pytest.approx(-1.0, abs=TOL_IDENTITY) and r["hi"] > -1.0


def test_reverse_helper():
    r = nm.method10(20, 12, 2, 16)
    rv = nm.reverse(r)
    assert (rv["diff"], rv["lo"], rv["hi"]) == (-r["diff"], -r["hi"], -r["lo"])


def test_level_and_z():
    assert nm.method10(20, 12, 2, 16)["z"] == nm.Z95 == 1.959963984540054
    r90, r95, r99 = (nm.method10(20, 12, 2, 16, level=lv) for lv in (0.90, 0.95, 0.99))
    assert r99["lo"] < r95["lo"] < r90["lo"] < r90["hi"] < r95["hi"] < r99["hi"]
    for bad in (0.0, 1.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            nm.method10(20, 12, 2, 16, level=bad)


def test_identity_and_version():
    r = nm.method10(20, 12, 2, 16)
    assert r["algorithm"] == nm.ALGORITHM == "newcombe1998_paired_method10" and r["version"] == nm.VERSION == "1.0.0"
    assert nm.interval(20, 12, 2, 16, method=8)["algorithm"] == "newcombe1998_paired_method8"
    with pytest.raises(ValueError):
        nm.interval(20, 12, 2, 16, method=9)


@pytest.mark.parametrize("bad, exc", [((-1, 2, 3, 4), ValueError), ((0, 0, 0, 0), ValueError),
                                      ((1.0, 2, 3, 4), TypeError), ((True, 2, 3, 4), TypeError),
                                      (("1", 2, 3, 4), TypeError)])
def test_count_validation(bad, exc):
    with pytest.raises(exc):
        nm.method10(*bad)


def test_numpy_integer_counts_accepted():
    r = nm.method10(np.int64(20), np.int32(12), np.int64(2), np.uint8(16))
    assert r == nm.method10(20, 12, 2, 16)
