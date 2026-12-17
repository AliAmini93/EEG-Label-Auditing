"""Interval-contradiction rules of the recovery analyses: is the reference accuracy on the wrong side of [L0, U0]?

Per cell, two one-sided p values test the wrong side: p_below (reference below L0: H1 mean(ref - L0) < 0) and
p_above (reference above U0: H1 mean(U0 - ref) < 0). The analyses used two rules, fixed per study:

Path A (network studies on Lee2019 and Dreyer2023, recovery.network_final)
    Holm over the decoders of one route (and both sides) within a study subset; a cell is contradicted if
    min(Holm p below, Holm p above) < 0.05.
Path B (DEAP segment studies, HS-Stroke copies, low-dose studies; recovery.leaky_cell)
    no multiplicity adjustment; a cell is contradicted if min(p_below, p_above) < 0.025.

These per-study rules are the historical default and reproduce every stored flag. A uniform rule is a post-outcome
sensitivity analysis (RA-2): applying Path A to every study changes one declared flag (DEAP arousal, band power 5-NN,
raw p 0.0104, Holm over six p values 0.062). The rule choice is an open owner decision; nothing here changes a stored
flag. Cells are not independent evidence units (they share participants).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .stats import holm

RULES = ("per-study", "path-A", "path-B")
PATH_A_ALPHA, PATH_B_ALPHA = 0.05, 0.025


def path_a(cells: dict) -> dict:
    """cells {name: (p_below, p_above)} -> {name: {"holm_below", "holm_above", "holm_min", "contradicted"}}."""
    two = {f"{k}|{s}": float(v[i]) for k, v in cells.items() for i, s in enumerate(("below", "above"))}
    h = holm(two)
    out = {}
    for k in cells:
        m = min(h[f"{k}|below"], h[f"{k}|above"])
        out[k] = {"holm_below": h[f"{k}|below"], "holm_above": h[f"{k}|above"], "holm_min": m, "contradicted": bool(m < PATH_A_ALPHA)}
    return out


def path_b(p_below: float, p_above: float) -> bool:
    return bool(min(float(p_below), float(p_above)) < PATH_B_ALPHA)


def table(families: dict, role: str) -> list[dict]:
    """RA-2 table: every cell of every family under Path A, Path B and per-side Holm, against its stored flag.

    families {family: {cell: {"below", "above", "stored", "rule" ("A" or "B"), "n"}}}."""
    rows = []
    for fam, cells in families.items():
        two = {f"{k}|{s}": v[s] for k, v in cells.items() for s in ("below", "above")}
        finite = all(np.isfinite(list(two.values())))
        h2 = holm(two)
        side = {s: holm({k: v[s] for k, v in cells.items()}) for s in ("below", "above")}
        for k, v in cells.items():
            pa = min(h2[f"{k}|below"], h2[f"{k}|above"])
            ps = min(side["below"][k], side["above"][k])
            a, b = bool(pa < PATH_A_ALPHA), path_b(v["below"], v["above"])
            rows.append({"family": fam, "role": role, "cell": k, "n": v["n"], "m_two_sided": len(two), "m_per_side": len(cells),
                         "all_p_finite": bool(finite), "historical_rule": f"Path {v['rule']}", "p_below_L0": v["below"],
                         "p_above_U0": v["above"], "stored_contradicted": v["stored"], "path_B_min_p_lt_0.025": b,
                         "path_A_holm_p": pa, "path_A_contradicted": a, "per_side_holm_p": ps, "per_side_lt_0.025": bool(ps < 0.025),
                         "per_side_lt_0.05": bool(ps < 0.05), "historical_rule_reproduced": bool((a if v["rule"] == "A" else b) == v["stored"]),
                         "flag_changes_under_path_A": a != v["stored"], "flag_changes_under_path_B": b != v["stored"]})
    return rows


# --------------------------------------------------------------------------------------------- recovery aggregates
def _b(c: dict, rule: str = "B") -> dict:
    return {"below": c["interval"]["ref_minus_L0"]["p_less"], "above": c["interval"]["U0_minus_ref"]["p_less"],
            "stored": c["interval"]["contradicted"], "rule": rule, "n": c["n"]}


def network_families(label: str, d: dict) -> tuple[dict, dict]:
    """Path-A families of one network recovery aggregate (recovery --kind network): declared subsets and the pilot."""
    prim, extra = {}, {}
    for sub in ("all", "r18_confirmatory_40", "r18_pilot_14"):
        if sub not in d:
            continue
        for ck, c in d[sub]["leaky_cells"].items():
            iv = c["interval"]
            tgt = extra if sub == "r18_pilot_14" else prim
            tgt.setdefault(f"{label}:{sub}:{ck.split('|')[0]}", {})[ck] = {
                "below": iv["p_wrong_side_below_L0"], "above": iv["p_wrong_side_above_U0"], "stored": iv["contradicted"],
                "rule": "A", "stored_holm": iv["wrong_side_holm_p"], "n": c["reference"]["n"]}
    return prim, extra


def segment_family(d: dict) -> dict:
    """Path-B family of one DEAP segment aggregate (recovery --kind segment)."""
    return {k: _b(c) for k, c in d["cells"].items()}


COPIES_SUFFIXES = (":waveform_only", ":row_only", ":pooled")


def _copies_base(family: str) -> str | None:
    """Label of an HS-Stroke copies family (keyed on the suffixes written by copies_families, not on the label)."""
    return next((family[: -len(s)] for s in COPIES_SUFFIXES if family.endswith(s)), None)


def copies_families(label: str, d: dict) -> dict:
    """HS-Stroke copies aggregate: waveform-flip cells and row-flip cells as separate families, and both in one Holm
    family (multiplicity sensitivity of the archived RA-2 only; the two kinds of cell are never pooled as evidence)."""
    hs = {k: _b(c) for k, c in d["cells"].items()}
    return {f"{label}:waveform_only": {k: v for k, v in hs.items() if "|waveform|" in k},
            f"{label}:row_only": {k: v for k, v in hs.items() if "|row|" in k}, f"{label}:pooled": hs}


def lowdose_families(label: str, d: dict) -> dict:
    out = {}
    for dose in ("dose_0.0125", "dose_0.05"):
        out[f"{label}:{dose}"] = {k: _b(c[dose]) for k, c in d["F1_low_dose"]["cells"].items()}
    for fr, v in d["F2_data_size"].items():
        out[f"{label}:fraction_{fr}"] = {k: _b(c) for k, c in v["cells"].items()}
    return out


# Archived layout of the recovery aggregates (paths relative to the archive root; see archive.py)
ARCHIVE = {"network": {"R19A_dreyer2023": "reports/r19/aggregate/R19_A_dreyer2023.json", "R19A_lee2019": "reports/r19/aggregate/R19_A_lee2019.json"},
           "segment": {"R19_C_deap_valence": "reports/r19/aggregate/R19_C_deap_valence.json",
                       "R19_C_deap_arousal": "reports/r19/aggregate/R19_C_deap_arousal.json",
                       "R19_C2_deap_networks": "reports/r19/aggregate/R19_C2_deap_networks.json"},
           "copies": {"R19_D_hsstroke": "reports/r19/aggregate/R19_D_hsstroke.json"},
           "lowdose": {"R19F1_dreyer2023": "reports/r19/aggregate/R19_F_dreyer2023.json", "R19F1_lee2019": "reports/r19/aggregate/R19_F_lee2019.json"}}


def families(inputs: dict) -> tuple[dict, dict]:
    """inputs {"network"|"segment"|"copies"|"lowdose": {label: aggregate dict}} -> (declared families, additional).

    Declared: network studies (all participants and the 40 confirmatory), DEAP, HS-Stroke. Additional: the 14-participant
    pilot subset and the low-dose studies (R19-F)."""
    prim, extra = {}, {}
    for label, d in inputs.get("network", {}).items():
        a, b = network_families(label, d)
        prim.update(a)
        extra.update(b)
    for label, d in inputs.get("segment", {}).items():
        prim[label] = segment_family(d)
    for label, d in inputs.get("copies", {}).items():
        prim.update(copies_families(label, d))
    for label, d in inputs.get("lowdose", {}).items():
        lab = label.replace("R19F1_", "")
        for k, v in lowdose_families("tmp", d).items():
            sub = k.split(":", 1)[1]
            extra[f"R19F1_{lab}:{sub}" if sub.startswith("dose_") else f"R19F2_{lab}:{sub}"] = v
    return prim, extra


def from_archive(root: str | Path) -> tuple[dict, dict]:
    root = Path(root)
    inputs = {kind: {lab: json.loads((root / rel).read_text(encoding="utf-8")) for lab, rel in m.items()} for kind, m in ARCHIVE.items()}
    return families(inputs)


def analyse(prim: dict, extra: dict) -> dict:
    rows = table(prim, "declared") + table(extra, "additional (R19-F, 14-participant development subset)")
    checks = {"historical_flags_reproduced_by_their_own_rule": all(r["historical_rule_reproduced"] for r in rows),
              "all_p_finite": all(r["all_p_finite"] for r in rows), "rows": len(rows)}
    for fam, cells in {**prim, **extra}.items():
        if next(iter(cells.values()))["rule"] == "A":
            h = path_a({k: (v["below"], v["above"]) for k, v in cells.items()})
            checks.setdefault("stored_path_A_holm_p_equal", True)
            for k, v in cells.items():
                st = v.get("stored_holm")
                if st is not None and (abs(h[k]["holm_below"] - st["below_L0"]) > 1e-12 or abs(h[k]["holm_above"] - st["above_U0"]) > 1e-12):
                    checks["stored_path_A_holm_p_equal"] = False
    ch = [r for r in rows if r["flag_changes_under_path_A"]]
    summary = {"label": "post-outcome sensitivity of the interval-contradiction rule; the per-study flags stay primary",
               "declared_family_entries": len(prim), "additional_family_entries": len(extra),
               "distinct_declared_cells": len({(_copies_base(r["family"]) or r["family"], r["cell"]) for r in rows if r["role"] == "declared"}),
               "changed_under_path_A": [{k: r[k] for k in ("family", "role", "cell", "n", "m_two_sided", "p_below_L0", "p_above_U0",
                                                            "stored_contradicted", "path_A_holm_p", "path_A_contradicted",
                                                            "per_side_holm_p", "per_side_lt_0.05")} for r in ch],
               "changed_under_path_B": [{k: r[k] for k in ("family", "role", "cell", "stored_contradicted", "path_B_min_p_lt_0.025")}
                                        for r in rows if r["flag_changes_under_path_B"]],
               "hsstroke_separate_vs_pooled_differ": [r["cell"] for r in rows if r["family"].endswith(":pooled") and _copies_base(r["family"])
                                                      and r["path_A_contradicted"] != next(
                                                          x["path_A_contradicted"] for x in rows if x["cell"] == r["cell"] and x["family"] != r["family"]
                                                          and _copies_base(x["family"]) == _copies_base(r["family"]))],
               "checks": checks}
    return {"rows": rows, "summary": summary}
