"""Paired difference interval for two audits applied to the same participants (Newcombe 1998)."""

from __future__ import annotations

import argparse
import json
import sys

from .. import newcombe, stats


def add_parser(sub) -> None:
    p = sub.add_parser("newcombe", help="paired difference interval (method 10 default) and exact McNemar p",
                       description=__doc__ + "\nCounts: a both audits flag, b only A, c only B, d neither.",
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in "abcd":
        p.add_argument(k, type=int)
    p.add_argument("--method", type=int, choices=(10, 8), default=10, help="10 (default) or 8 (legacy, labelled)")
    p.add_argument("--level", type=float, default=0.95)
    p.set_defaults(func=run)


def run(a) -> int:
    if min(a.a, a.b, a.c, a.d) < 0 or a.a + a.b + a.c + a.d == 0:
        print("error: counts must be non-negative with a positive total", file=sys.stderr)
        return 2
    r = newcombe.interval(a.a, a.b, a.c, a.d, level=a.level, method=a.method)
    r["mcnemar_exact_p"] = stats.mcnemar_exact(a.b, a.c)
    if a.method == 8:
        r["note"] = "legacy method 8 (uncorrected phi numerator), for reproduction only; method 10 is the default"
    print(json.dumps(r, default=float))
    return 0
