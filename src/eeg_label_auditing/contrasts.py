"""Contrast tables of matched-refit families (one row per paired contrast) and their recheck from the counts.

A row carries the 2 x 2 counts, both paired intervals (Newcombe 1998 method 10, the default, and method 8, the legacy
interval of the frozen first analysis), the exact McNemar p value, the Holm-adjusted p value within its family, both
guards and the classification under each interval. recheck() recomputes every derived number of a row from its
counts and guard columns, so an archived table can be checked without the participant-level units behind it.
"""

from __future__ import annotations

import math

from . import matched, newcombe, stats

ORDER = (("classical", "MDM"), ("classical", "CSPLDA"), ("classical", "TSLR"), ("classical", "TSSVM"), ("classical", "TS1NN"),
         ("network", "EEGNet"), ("network", "Shallow"))
RA1_LABEL = "RA-1 (post-outcome): LD-HTc vs IRL-rho"
E1P_LABEL = "E1-P (frozen primary): LD-RR vs IRL-rho"
S8_LABEL = "S8 (frozen secondary): LD-HTc vs IRL-HTc"


def ra1_items(networks: bool) -> list[tuple]:
    """RA-1: LD scored with the per-run HTc statistic against IRL with its native rho statistic (N2000, k = 10)."""
    return [(f, "N2000", "G2000", d, "LD_HTc", "IRL") for f, d in ORDER if networks or f == "classical"]


def _status(blk: dict, diff: float, guard_a: dict, guard_b: dict) -> str:
    if blk["holm_p"] < 0.05:
        g, who = (guard_b, blk["B"]) if diff < 0 else (guard_a, blk["A"])
        return f"Holm-significant; {who} reference guard {'FAILED' if g['failed'] else 'not contradicted'}"
    return "not Holm-significant"


def row(key: str, blk: dict, m: int, label: str) -> dict:
    p = blk["primary"]
    cnt = (p["both"], p["A_only"], p["B_only"], p["neither"])
    r10, r8 = newcombe.method10(*cnt), newcombe.method8_legacy(*cnt)
    cls10 = matched.classify({**p, "newcombe95": [r10["lo"], r10["hi"]]}, blk["holm_p"], blk["guard_A"], blk["guard_B"])
    cls8 = matched.classify({**p, "newcombe95": [r8["lo"], r8["hi"]]}, blk["holm_p"], blk["guard_A"], blk["guard_B"])
    fam, route, dec, _ = key.split("|")
    ga, gb = blk["guard_A"], blk["guard_B"]
    return {"family": label, "decoder_family": fam, "decoder": dec, "route": route, "arm_A": blk["A"], "arm_B": blk["B"], "k": blk["k"],
            "n": p["n"], "both": p["both"], "A_only": p["A_only"], "B_only": p["B_only"], "neither": p["neither"],
            "detected_A": p["both"] + p["A_only"], "detected_B": p["both"] + p["B_only"], "rate_A": p["p_A"], "rate_B": p["p_B"],
            "diff_A_minus_B": p["diff"], "m10_lo_A_minus_B": r10["lo"], "m10_hi_A_minus_B": r10["hi"], "diff_B_minus_A": -p["diff"],
            "m10_lo_B_minus_A": -r10["hi"], "m10_hi_B_minus_A": -r10["lo"], "m8_frozen_lo_A_minus_B": r8["lo"],
            "m8_frozen_hi_A_minus_B": r8["hi"], "mcnemar_p": p["mcnemar_p"], "holm_m": m, "holm_p": blk["holm_p"],
            "holm_significant": bool(blk["holm_p"] < 0.05), "classification_frozen_rule_m8": cls8,
            "classification_m10": cls10, "class_same_m8_m10": cls10 == cls8,
            "guard_A_rejections": ga["false_rejection"]["detected"], "guard_A_cp_lo": ga["false_rejection"]["cp95"][0],
            "guard_A_cp_hi": ga["false_rejection"]["cp95"][1], "guard_A_null_mean": ga["null_mean"]["mean"],
            "guard_A_null_lo": ga["null_mean"]["lo"], "guard_A_null_hi": ga["null_mean"]["hi"], "guard_A_failed": ga["failed"],
            "guard_B_rejections": gb["false_rejection"]["detected"], "guard_B_cp_lo": gb["false_rejection"]["cp95"][0],
            "guard_B_cp_hi": gb["false_rejection"]["cp95"][1], "guard_B_null_mean": gb["null_mean"]["mean"],
            "guard_B_null_lo": gb["null_mean"]["lo"], "guard_B_null_hi": gb["null_mean"]["hi"], "guard_B_failed": gb["failed"],
            "guard_qualified_status": _status(blk, p["diff"], ga, gb), "undefined_A": blk["undefined_A"],
            "undefined_B": blk["undefined_B"], "degenerate_sensitive": blk["degenerate_sensitive"], "dropped_missing": blk["dropped_missing"]}


def family_rows(fam: dict, label: str) -> list[dict]:
    return [row(k, b, fam["m"], label) for k, b in fam["contrasts"].items()]


def frechet_bounds(a: int, b: int, n: int) -> dict:
    """Range of the exact McNemar p value over all 2 x 2 tables with marginals a, b (detections of A and B) and n."""
    ps = [stats.mcnemar_exact(a - k, b - k) for k in range(max(0, a + b - n), min(a, b) + 1)]
    return {"p_min": min(ps), "p_max": max(ps), "both_min": max(0, a + b - n), "both_max": min(a, b)}


def table(res: dict) -> tuple[list[dict], dict]:
    """Rows and summary of the RA-1 comparison from a matched-analyse output (RA-1 rows only with --sensitivity ra1)."""
    e1p = res["E1_P_primary_k10"]
    e1p_irl = {"m": e1p["m"], "contrasts": {k: b for k, b in e1p["contrasts"].items() if k.endswith("LD-IRL")}}
    rows = []
    ra1 = res.get("RA1_post_outcome")
    if ra1:
        rows += family_rows(ra1["family"], RA1_LABEL)
    rows += family_rows(e1p_irl, E1P_LABEL) + family_rows(res["S8_common_statistic_HTc_k10"], S8_LABEL)
    h7 = stats.holm({k: b["primary"]["mcnemar_p"] for k, b in e1p_irl["contrasts"].items()})
    count = {lab: sum(r["holm_significant"] and r["diff_B_minus_A"] > 0 for r in rows if r["family"] == lab)
             for lab in (RA1_LABEL, E1P_LABEL, S8_LABEL)}
    summary = {"label": "Post-outcome sensitivity comparison (not part of the frozen primary families); neither estimator nor "
                        "this pairing is claimed to be uniquely optimal or uniquely fair.",
               "holm_significant_IRL_more": {"RA-1": count[RA1_LABEL] if ra1 else None, "E1-P (Holm over all 14)": count[E1P_LABEL],
                                             "S8": count[S8_LABEL]},
               "E1P_LD_IRL_under_Holm7_descriptive": int(sum(v < 0.05 for v in h7.values())),
               "RA1_present": bool(ra1)}
    if ra1:
        summary["RA1_significant_decoders"] = [r["decoder"] for r in rows if r["family"] == RA1_LABEL and r["holm_significant"]]
        summary["frechet_bounds"] = {r["decoder"]: frechet_bounds(r["detected_A"], r["detected_B"], r["n"])
                                     for r in rows if r["family"] == RA1_LABEL}
    return rows, summary


# --------------------------------------------------------------------------------------------------- recheck
def _num(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def _bool(x) -> bool:
    return x is True or x == "True"


def recheck(rows: list[dict], tol: float = 1e-9) -> tuple[list[dict], dict]:
    """Recompute every derived column of contrast rows (as strings from a TSV, or as written) from their counts and guard
    columns. Holm is recomputed within each family label; holm_m must equal the family size, except for E1-P rows,
    whose Holm family (m = 14) also holds the LD-PERM-F contrasts: there the stored Holm p is checked for consistency
    (>= the raw p, <= 1, m recorded) but not recomputed."""
    out, by_fam = [], {}
    for r in rows:
        by_fam.setdefault(r["family"], []).append(r)
    holm = {}
    for lab, rs in by_fam.items():
        ps = {i: stats.mcnemar_exact(int(r["A_only"]), int(r["B_only"])) for i, r in enumerate(rs)}
        complete = int(rs[0]["holm_m"]) == len(rs)
        h = stats.holm(ps) if complete else {}
        for i, r in enumerate(rs):
            holm[id(r)] = (ps[i], h.get(i), complete)
    worst, mismatches = 0.0, 0
    for r in rows:
        a, b, c, d = (int(r[k]) for k in ("both", "A_only", "B_only", "neither"))
        n = a + b + c + d
        p_raw, p_holm, complete = holm[id(r)]
        r10, r8 = newcombe.method10(a, b, c, d), newcombe.method8_legacy(a, b, c, d)
        hp = p_holm if complete else _num(r["holm_p"])
        ga, gb = {"failed": _bool(r["guard_A_failed"])}, {"failed": _bool(r["guard_B_failed"])}
        diff = (a + b) / n - (a + c) / n
        want = {"n": n, "detected_A": a + b, "detected_B": a + c, "rate_A": (a + b) / n, "rate_B": (a + c) / n,
                "diff_A_minus_B": diff, "diff_B_minus_A": -diff, "m10_lo_A_minus_B": r10["lo"], "m10_hi_A_minus_B": r10["hi"],
                "m10_lo_B_minus_A": -r10["hi"], "m10_hi_B_minus_A": -r10["lo"], "m8_frozen_lo_A_minus_B": r8["lo"],
                "m8_frozen_hi_A_minus_B": r8["hi"], "mcnemar_p": p_raw}
        if complete:
            want["holm_p"] = p_holm
        diffs = [abs(_num(r[k]) - v) for k, v in want.items()]
        num_diff = float("inf") if any(not math.isfinite(x) for x in diffs) else max(diffs)     # a blank or NaN cell fails
        g_cp = {}
        for s in "AB":
            lo, hi = stats.clopper_pearson(int(r[f"guard_{s}_rejections"]), n)
            g_cp[s] = max(abs(lo - _num(r[f"guard_{s}_cp_lo"])), abs(hi - _num(r[f"guard_{s}_cp_hi"])))
        blk = {"holm_p": hp, "A": r["arm_A"], "B": r["arm_B"]}
        cls10 = matched.classify({"diff": diff, "newcombe95": [r10["lo"], r10["hi"]]}, hp, ga, gb)
        cls8 = matched.classify({"diff": diff, "newcombe95": [r8["lo"], r8["hi"]]}, hp, ga, gb)
        guard_rule = all(_bool(r[f"guard_{s}_failed"]) == (_num(r[f"guard_{s}_cp_lo"]) > 0.05 or
                                                          not (_num(r[f"guard_{s}_null_lo"]) <= 0.0 <= _num(r[f"guard_{s}_null_hi"])))
                         for s in "AB")
        strings = {"classification_m10": cls10, "classification_frozen_rule_m8": cls8, "class_same_m8_m10": str(cls10 == cls8),
                   "holm_significant": str(hp < 0.05), "guard_qualified_status": _status(blk, diff, ga, gb)}
        str_ok = all(str(r[k]) == v for k, v in strings.items())
        holm_ok = complete or (p_raw - tol <= hp <= 1.0 + tol)
        ok = num_diff <= tol and str_ok and guard_rule and holm_ok
        worst = max(worst, num_diff if math.isfinite(num_diff) else math.inf)
        mismatches += not ok
        out.append({"family": r["family"], "decoder": r["decoder"], "route": r["route"], "arm_A": r["arm_A"], "arm_B": r["arm_B"],
                    "max_abs_numeric_difference": num_diff, "guard_cp_max_abs_difference_if_guard_n_equals_n": max(g_cp.values()),
                    "holm_recomputed": complete, "strings_equal": str_ok, "guard_rule_consistent": guard_rule, "pass": ok})
    return out, {"rows": len(rows), "families": {k: len(v) for k, v in by_fam.items()}, "mismatches": mismatches,
                 "max_abs_numeric_difference": worst, "tolerance": tol}
