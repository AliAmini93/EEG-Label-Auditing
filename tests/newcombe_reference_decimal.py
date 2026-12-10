"""Separately written high-precision reference for Newcombe (1998) methods 8 and 10 (test-only).

Written from the article text, not from eeg_label_auditing/newcombe.py and not from the legacy helper:
  - Wilson limits are found as the two roots of |xi - p| = z sqrt(xi (1 - xi) / n) (Newcombe 1998 p. 2639, method 8)
    by bisection in 50-digit Decimal arithmetic, instead of the closed-form quadratic solution used by the helpers;
  - phi = (eh - fg)/sqrt((e+f)(g+h)(e+g)(f+h)), 0 if that denominator is 0; method 10 replaces the numerator by
    max(eh - fg - n/2, 0) if eh > fg (p. 2639);
  - interval theta_hat - delta to theta_hat + epsilon with theta_hat = (f - g)/n.
z is the same 95 % constant (1.959963984540054) so that the comparison isolates the interval arithmetic.
Not for production use; slow by design.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

Z95_TEXT = "1.959963984540054"
PREC = 50
ITER = 140          # 2**-140 ~ 7e-43, far below float64 resolution


def _root(lo, hi, g, inside_is_lo):
    """Bisection between the inside point p (g(p) <= 0) and an outside end (g >= 0). The predicate g(mid) < 0 picks
    the side explicitly, so a double root at p = 0 or 1 is not mistaken for the outside end."""
    for _ in range(ITER):
        mid = (lo + hi) / 2
        if (g(mid) < 0) == inside_is_lo:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def wilson_ref(x: int, n: int):
    with localcontext() as ctx:
        ctx.prec = PREC
        z = Decimal(Z95_TEXT)
        p = Decimal(x) / Decimal(n)

        def g(xi):
            return (xi - p) ** 2 - z * z * xi * (1 - xi) / n

        lo = Decimal(0) if x == 0 else _root(Decimal(0), p, g, inside_is_lo=False)
        hi = Decimal(1) if x == n else _root(p, Decimal(1), g, inside_is_lo=True)
        return lo, hi


def newcombe_ref(e: int, f: int, g: int, h: int, method: int):
    """(lo, hi, phi) as floats, for (e, f, g, h) = (both, first only, second only, neither); method 8 or 10."""
    if method not in (8, 10):
        raise ValueError("method must be 8 or 10")
    with localcontext() as ctx:
        ctx.prec = PREC
        n = e + f + g + h
        p2, p3 = Decimal(e + f) / n, Decimal(e + g) / n
        l2, u2 = wilson_ref(e + f, n)
        l3, u3 = wilson_ref(e + g, n)
        den = Decimal((e + f) * (g + h) * (e + g) * (f + h))
        num = Decimal(e * h - f * g)
        if method == 10 and e * h > f * g:
            num = max(num - Decimal(n) / 2, Decimal(0))
        phi = num / den.sqrt() if den > 0 else Decimal(0)
        dl2, du2, dl3, du3 = p2 - l2, u2 - p2, p3 - l3, u3 - p3
        delta = max(dl2 * dl2 - 2 * phi * dl2 * du3 + du3 * du3, Decimal(0)).sqrt()
        eps = max(du2 * du2 - 2 * phi * du2 * dl3 + dl3 * dl3, Decimal(0)).sqrt()
        th = Decimal(f - g) / n
        return float(th - delta), float(th + eps), float(phi)
