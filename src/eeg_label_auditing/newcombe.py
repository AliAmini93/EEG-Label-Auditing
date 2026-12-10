"""Newcombe (1998) interval for the difference of two paired proportions: method 10 (default) and method 8 (legacy).

Algorithm identity: ALGORITHM = "newcombe1998_paired_method10", VERSION = "1.0.0".

Source: R. G. Newcombe (1998). Improved confidence intervals for the difference between binomial proportions based
on paired data. Statistics in Medicine 17:2635-2650.
  - Table I (p. 2636): cells e (+,+), f (+,-), g (-,+), h (-,-); theta = pi_2 - pi_3, estimated by (f - g)/n.
  - Section 5, method 8 (p. 2639): interval theta_hat - delta to theta_hat + epsilon with
        delta   = sqrt(dl2^2 - 2 phi dl2 du3 + du3^2),  epsilon = sqrt(du2^2 - 2 phi du2 dl3 + dl3^2),
        dl2 = (e+f)/n - l2, du2 = u2 - (e+f)/n, dl3 = (e+g)/n - l3, du3 = u3 - (e+g)/n,
    (l2, u2) and (l3, u3) the Wilson score limits (no continuity correction) for (e+f)/n and (e+g)/n, and
        phi = (eh - fg) / sqrt((e+f)(g+h)(e+g)(f+h)),  but phi = 0 if this denominator is 0.
  - Section 5, method 10 (p. 2639): "as method 8 above, but with the numerator of phi replaced by
    max(eh - fg - n/2, 0) if eh > fg."  When eh <= fg the numerator (zero or negative) is kept unchanged.
  The operational rule phi = 0 if and only if a marginal total is zero reproduces every method-8 and method-10 row
  of Table III (pp. 2641-2642) except one printed method-10 lower limit that contradicts the article's own rule
  (row e,f,g,h = 1,97,1,1: printed 0.8736; the rule gives the method-8 value, printed 0.8737). The implementation
  follows the rule; see tests/test_newcombe.py.
  This is NOT method 9 (continuity-corrected Wilson limits) and NOT a McNemar continuity correction.

Count ordering: a = both audits flag (e), b = audit A only (f), c = audit B only (g), d = neither (h);
diff = p_A - p_B = (b - c)/n. For a contrast stored as A - B, the B - A interval is [-hi, -lo].

Numerical policy: float64 throughout, no internal rounding and no clipping. The 95 % level uses
z = 1.959963984540054 (scipy.stats.norm.ppf(0.975)); other levels use statistics.NormalDist().inv_cdf.
diff is computed as (a+b)/n - (a+c)/n. The two square roots are taken of max(q, 0.0): q >= 0 in exact arithmetic for
|phi| <= 1; the guard only absorbs floating-point residue. Rounding to displayed precision belongs to the table and
figure generators, never here.

Validation: counts must be non-negative integers (bool rejected), n = a+b+c+d > 0, 0 < level < 1;
n = 0 raises ValueError (the interval is undefined).

Method 8 is available only through :func:`method8_legacy` (or ``interval(..., method=8)``) to reproduce intervals
computed with the uncorrected coefficient. New analyses use :func:`method10`, the default everywhere in this package.
Standard library only.
"""

from __future__ import annotations

import math
import numbers
from statistics import NormalDist

ALGORITHM = "newcombe1998_paired_method10"
VERSION = "1.0.0"
SOURCE = ("Newcombe RG (1998) Statistics in Medicine 17:2635-2650, Section 5 methods 8 and 10 (p. 2639), "
          "Table I (p. 2636), Table III (pp. 2641-2642)")
Z95 = 1.959963984540054          # scipy.stats.norm.ppf(0.975)


def _z(level: float) -> float:
    if not (isinstance(level, numbers.Real) and 0.0 < float(level) < 1.0):
        raise ValueError(f"level must be in (0, 1); got {level!r}")
    if float(level) == 0.95:
        return Z95
    return NormalDist().inv_cdf(1.0 - (1.0 - float(level)) / 2.0)


def _check_counts(*cells) -> tuple[int, int, int, int]:
    out = []
    for name, x in zip(("a", "b", "c", "d"), cells):
        if isinstance(x, bool) or not isinstance(x, numbers.Integral):
            raise TypeError(f"count {name} must be an integer, got {type(x).__name__}")
        if x < 0:
            raise ValueError(f"count {name} must be non-negative, got {x}")
        out.append(int(x))
    if sum(out) == 0:
        raise ValueError("n = a + b + c + d must be positive (interval undefined for n = 0)")
    return tuple(out)


def wilson(x: int, n: int, z: float) -> tuple[float, float]:
    """Wilson score limits without continuity correction."""
    p = x / n
    den = 2.0 * (n + z * z)
    rad = z * math.sqrt(z * z + 4.0 * x * (1.0 - p))
    return (2.0 * x + z * z - rad) / den, (2.0 * x + z * z + rad) / den


def phi_numerator(a: int, b: int, c: int, d: int, method: int) -> float:
    """eh - fg (method 8) or Newcombe's corrected numerator (method 10): max(eh - fg - n/2, 0) only if eh > fg."""
    num = a * d - b * c
    if method == 10 and num > 0:
        return max(num - (a + b + c + d) / 2.0, 0.0)
    return float(num)


def interval(a: int, b: int, c: int, d: int, level: float = 0.95, method: int = 10) -> dict:
    """Newcombe square-and-add interval for p_A - p_B from paired counts (a, b, c, d) = (both, A only, B only, neither).

    method = 10 (default, corrected phi) or 8 (uncorrected phi; legacy arithmetic, for reproduction only)."""
    if method not in (8, 10):
        raise ValueError("method must be 8 or 10 (method 9 is not implemented here)")
    a, b, c, d = _check_counts(a, b, c, d)
    z = _z(level)
    n = a + b + c + d
    pa, pb = (a + b) / n, (a + c) / n
    la, ua = wilson(a + b, n, z)
    lb, ub = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    raw = a * d - b * c
    num = phi_numerator(a, b, c, d, method)
    phi = num / math.sqrt(den) if den > 0 else 0.0
    dl = math.sqrt(max((pa - la) ** 2 - 2.0 * phi * (pa - la) * (ub - pb) + (ub - pb) ** 2, 0.0))
    du = math.sqrt(max((ua - pa) ** 2 - 2.0 * phi * (ua - pa) * (pb - lb) + (pb - lb) ** 2, 0.0))
    diff = pa - pb
    return {"algorithm": ALGORITHM if method == 10 else "newcombe1998_paired_method8", "version": VERSION,
            "method": method, "level": float(level), "z": z, "n": n, "diff": diff,
            "lo": diff - dl, "hi": diff + du, "phi": phi,
            "phi_uncorrected": (raw / math.sqrt(den)) if den > 0 else 0.0,
            "phi_correction_applied": bool(method == 10 and den > 0 and raw > 0),
            "zero_marginal": den == 0}


def method10(a: int, b: int, c: int, d: int, level: float = 0.95) -> dict:
    """Corrected interval (Newcombe 1998 method 10). The only entry point new analyses should use."""
    return interval(a, b, c, d, level=level, method=10)


def reverse(res: dict) -> dict:
    """B - A form of an A - B result: difference and endpoints change sign, endpoints swap."""
    return {**res, "diff": -res["diff"], "lo": -res["hi"], "hi": -res["lo"]}


def method8_legacy(a: int, b: int, c: int, d: int, level: float = 0.95) -> dict:
    """LEGACY: Newcombe (1998) method 8 (uncorrected phi). For reproducing historical intervals only; never a default."""
    return interval(a, b, c, d, level=level, method=8)
