"""Legacy paired interval of the first matched-refit analysis, copied verbatim (wilson, newcombe_paired) for
reproduction tests only. Its docstring says "method 10", but it computes Newcombe (1998) METHOD 8 (uncorrected
phi numerator); the package default is method 10 (eeg_label_auditing.newcombe).
"""

from __future__ import annotations

import numpy as np

ALGORITHM = "newcombe1998_paired_method8_legacy"


def wilson(x: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = x / n
    den = 2.0 * (n + z * z)
    rad = z * np.sqrt(z * z + 4.0 * x * (1.0 - p))
    return float((2.0 * x + z * z - rad) / den), float((2.0 * x + z * z + rad) / den)


def newcombe_paired(a: int, b: int, c: int, d: int) -> dict:
    """Newcombe (1998) method 10 interval for the difference of paired proportions p_A - p_B.

    a: both positive; b: A only; c: B only; d: neither."""
    n = a + b + c + d
    pa, pb = (a + b) / n, (a + c) / n
    la, ua = wilson(a + b, n)
    lb, ub = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / np.sqrt(den) if den > 0 else 0.0
    dl = np.sqrt(max((pa - la) ** 2 - 2.0 * phi * (pa - la) * (ub - pb) + (ub - pb) ** 2, 0.0))
    du = np.sqrt(max((ua - pa) ** 2 - 2.0 * phi * (ua - pa) * (pb - lb) + (pb - lb) ** 2, 0.0))
    diff = pa - pb
    return {"diff": float(diff), "lo": float(diff - dl), "hi": float(diff + du), "phi": float(phi)}



def method8_legacy(a: int, b: int, c: int, d: int) -> dict:
    r = newcombe_paired(a, b, c, d)
    return {"algorithm": ALGORITHM, "diff": r["diff"], "lo": r["lo"], "hi": r["hi"], "phi": r["phi"]}
