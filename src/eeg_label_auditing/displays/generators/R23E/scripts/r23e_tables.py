#!/usr/bin/env python3
"""R23E V16/V19: exact numerical tables for values that were shown only graphically.

V16  tab_s_estar_s2only.tex   the 26 rows of Supplementary Figure S2 that appear in no table: 20 pre-specified weak-leak
                              classical cells (R18-C1, both cohorts) and 6 Lee2019 network rows of the 40-participant
                              subset (R19-A, exploratory).
V19a tab_s_fig4a_inflation.tex the 24 inflation estimates of main Figure 4a with their 95 % t limits and tau-hat.
V19b tab_s_fig4b_leaky.tex     the 14 classical leaky-score errors A0 - reference of main Figure 4b with 95 % t limits.

Every value is read from a committed cohort-level aggregate by an explicit key path (no recomputation, no new
inference) and cross-checked against the plotted-value ledgers of R23D (the figures' own source records). Displayed
values: percentage points, at least 3 decimals; more decimals where 3 would print zero or lose the sign.
Writes the three table bodies into the active manuscript, unrounded TSVs into R23E/tables and a QA record into
R23E/qa/numerical_table_verification.json. Exit 1 on any mismatch.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PUB = ROOT / "publication" / "label_auditing_r23_20261209"
MS = PUB / "manuscript"
E = PUB / "R23E"
PLOT_REC = PUB / "R23D" / "figures" / "PLOTTED_fig_recovery.tsv"
PLOT_S2 = PUB / "R23D" / "figures" / "PLOTTED_figS_estar_inventory.tsv"
AGG = {
    "C1L": "reports/r18/aggregate/C1_lee2019_tests.json",
    "C1D": "reports/r18/aggregate/C1_dreyer2023_tests.json",
    "R19A": "reports/r19/aggregate/R19_A_dreyer2023.json",
    "R19AL": "reports/r19/aggregate/R19_A_lee2019.json",
    "R19C": "reports/r19/aggregate/R19_C_deap_valence.json",
    "R19CA": "reports/r19/aggregate/R19_C_deap_arousal.json",
    "R19C2": "reports/r19/aggregate/R19_C2_deap_networks.json",
    "R19D": "reports/r19/aggregate/R19_D_hsstroke.json",
}
DEC = {"MDM": "MDM", "CSPLDA": "CSP+LDA", "TSLR": "TS+LR", "TSSVM": "TS+SVM", "TS1NN": "TS+1NN", "TSMLP": "TS+MLP",
       "EEGNet": "EEGNet", "Shallow": "ShallowConvNet", "KNN": "band power 5-NN", "LR": "band power LR",
       "SVM": "band power SVM"}
REF = {"W500": "G500", "W1000": "G1000", "N2000": "G2000", "Sout": "Sin"}
FAIL: list[str] = []
_cache: dict = {}


def agg(key: str) -> dict:
    if key not in _cache:
        _cache[key] = json.loads((ROOT / AGG[key]).read_text())
    return _cache[key]


def get(key: str, path: list[str]):
    x = agg(key)
    for p in path:
        x = x[p]
    return x


def ptr(key: str, path: list[str]) -> str:
    return AGG[key] + ":/" + "/".join(path)


def fmt(v_pp: float, nd: int = 3) -> str:
    """Signed fixed-point string with at least nd decimals; more if nd would print zero or lose the sign."""
    if not math.isfinite(v_pp):
        raise ValueError("non-finite value")
    while True:
        s = f"{v_pp:+.{nd}f}"
        if float(s) != 0.0 or v_pp == 0.0:
            break
        nd += 1
        if nd > 12:
            break
    if (float(s) > 0) != (v_pp > 0) and v_pp != 0.0:
        raise ValueError("sign lost")
    return s


def tex(s: str) -> str:
    return "$" + s.replace("-", "-") + "$"


def ci_tex(m, lo, hi) -> tuple[str, list[str]]:
    a, b, c = fmt(m), fmt(lo), fmt(hi)
    return f"{tex(a)} [{tex(b)}, {tex(c)}]", [a, b, c]


def check(cond: bool, what: str) -> None:
    if not cond:
        FAIL.append(what)


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def read_tsv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def displayed_ok(shown: list[str], vals_pp: list[float]) -> bool:
    for s, v in zip(shown, vals_pp):
        nd = len(s.split(".")[1])
        if abs(float(s) - v) > 0.5 * 10 ** (-nd) + 1e-12 or (v != 0 and (float(s) > 0) != (v > 0)):
            return False
    return True


# ===================================================================================================== V16
plot_s2 = read_tsv(PLOT_S2)
v16_rows, v16_tsv = [], []
for coh_key, coh, n_exp in (("C1L", "Lee2019", 40), ("C1D", "Dreyer2023", 83)):
    weak = get(coh_key, ["C3", "weak_leak_cells"])
    check(len(weak) == 10, f"V16 {coh}: {len(weak)} weak-leak cells, expected 10")
    for cell, x in weak.items():
        route, dec = cell.split("|")
        e = x["E_star"]["error"]
        check(e["n"] == n_exp, f"V16 {coh} {cell}: n {e['n']}")
        pl = [r for r in plot_s2 if r["source"] == AGG[coh_key] and r["key_path"].startswith(f"/C3/weak_leak_cells/{cell}/E_star/error")]
        check(len(pl) == 1, f"V16 {coh} {cell}: {len(pl)} plotted rows")
        vals = [100 * e["mean"], 100 * e["lo"], 100 * e["hi"]]
        if pl:
            check(all(close(v, float(pl[0][k])) for v, k in zip(vals, ("source_point", "source_lo", "source_hi"))),
                  f"V16 {coh} {cell}: aggregate differs from the S2 plotted ledger")
        s, shown = ci_tex(*vals)
        check(displayed_ok(shown, vals), f"V16 {coh} {cell}: display")
        ndom = int(x["n_identity_dominated"])
        check(x["excluded_as_identity_dominated"] is False, f"V16 {coh} {cell}: dominated flag")
        check(x["expectation_not_worse_by_1pp"] is True, f"V16 {coh} {cell}: recorded expectation flag")
        v16_rows.append(f"{coh} & {route} & {REF[route]} & {DEC[dec]} & descriptive & {e['n']} & 0.05; 20 & {s} & "
                        f"{ndom} of {e['n']} \\\\")
        v16_tsv.append([coh, route, REF[route], DEC[dec], "R18-C1 confirmatory", e["n"], 0.05, 20, *map(repr, vals),
                        *shown, ndom, ptr(coh_key, ["C3", "weak_leak_cells", cell, "E_star", "error"])])
nets40 = get("R19AL", ["r18_confirmatory_40"])
check(nets40["n_participants"] == 40, "V16 networks: n_participants")
for cell, x in nets40["leaky_cells"].items():
    route, dec = cell.split("|")
    e = x["E_star"]["error"]
    pl = [r for r in plot_s2 if r["source"] == AGG["R19AL"] and "r18_confirmatory_40" in r["key_path"]
          and f"/{cell}/" in r["key_path"]]
    check(len(pl) == 1, f"V16 Lee2019-40 {cell}: {len(pl)} plotted rows")
    vals = [100 * e["mean"], 100 * e["lo"], 100 * e["hi"]]
    if pl:
        check(all(close(v, float(pl[0][k])) for v, k in zip(vals, ("source_point", "source_lo", "source_hi"))),
              f"V16 Lee2019-40 {cell}: aggregate differs from the S2 plotted ledger")
    s, shown = ci_tex(*vals)
    check(displayed_ok(shown, vals), f"V16 Lee2019-40 {cell}: display")
    ndom = int(x["n_identity_dominated"])
    v16_rows.append(f"Lee2019 & {route} & {REF[route]} & {DEC[dec]} & exploratory & {e['n']} & 0.05; 10 & {s} & "
                    f"{ndom} of {e['n']} \\\\")
    v16_tsv.append(["Lee2019", route, REF[route], DEC[dec], "R19-A exploratory (40 of 54)", e["n"], 0.05, 10,
                    *map(repr, vals), *shown, ndom, ptr("R19AL", ["r18_confirmatory_40", "leaky_cells", cell, "E_star", "error"])])
s2_only = [r for r in plot_s2 if "weak_leak_cells" in r["key_path"] or "r18_confirmatory_40" in r["key_path"]]
check(len(v16_rows) == 26 and len(s2_only) == 26, f"V16: {len(v16_rows)} table rows, {len(s2_only)} S2-only plotted rows")

# ===================================================================================================== V19a
plot_rec = read_tsv(PLOT_REC)
pa = [r for r in plot_rec if r["panel"] == "a"]
check(len(pa) == 24, f"V19a: {len(pa)} panel-a rows")
v19a_rows, v19a_tsv = [], []
SPEC = (("R19A", "Dreyer2023", "prospective", "all"), ("R19AL", "Lee2019", "exploratory", "all"),
        ("R19C", "DEAP valence", "prospective", "cells"), ("R19CA", "DEAP arousal", "secondary", "cells"),
        ("R19C2", "DEAP valence", "prospective", "cells"), ("R19D", "HS-Stroke", "prospective", "cells"))
for key, coh, status, kind in SPEC:
    cells = get(key, ["all", "leaky_cells"]) if kind == "all" else get(key, ["cells"])
    for cell, x in cells.items():
        if kind == "all":
            inf, tau, n, base = x["leaky"]["error"], x["tau"]["mean"], x["tau"]["n"], ["all", "leaky_cells", cell]
            inf_path, tau_path = base + ["leaky", "error"], base + ["tau", "mean"]
        else:
            inf, tau, n, base = x["inflation"], x["tau"]["mean"], x["n"], ["cells", cell]
            inf_path, tau_path = base + ["inflation"], base + ["tau", "mean"]
        parts = cell.split("|")
        route, dec = parts[0], parts[-1]
        unit = f" ({parts[1]} flips)" if len(parts) == 3 else ""
        pl = [r for r in pa if r["element"] == f"{AGG[key]}|{cell}"]
        check(len(pl) == 1, f"V19a {key} {cell}: {len(pl)} plotted rows")
        vals = [100 * inf["mean"], 100 * inf["lo"], 100 * inf["hi"]]
        if pl:
            check(all(close(v, float(pl[0][k])) for v, k in zip(vals, ("source_point", "source_lo", "source_hi"))),
                  f"V19a {key} {cell}: aggregate differs from the Figure 4 plotted ledger")
        s, shown = ci_tex(*vals)
        check(displayed_ok(shown, vals), f"V19a {key} {cell}: display")
        t = fmt(100 * tau)
        ref = {"W500": "G500", "W1000": "G1000", "N2000": "G2000", "DW": "DG", "HR": "HG"}[route]
        v19a_rows.append(f"{coh} & {status} & {route} & {ref} & {DEC.get(dec, dec)}{unit} & {n} & {tex(t)} & {s} \\\\")
        v19a_tsv.append([coh, status, route, ref, DEC.get(dec, dec) + unit, n, repr(100 * tau), t, *map(repr, vals), *shown,
                         ptr(key, inf_path), ptr(key, tau_path)])
check(len(v19a_rows) == 24, f"V19a: {len(v19a_rows)} rows")

# ===================================================================================================== V19b
pb = [r for r in plot_rec if r["panel"] == "b" and r["series"] == "leaky" and "/C3/" in r["key_path"]]
check(len(pb) == 14, f"V19b: {len(pb)} classical leaky rows in panel b")
v19b_rows, v19b_tsv = [], []
for coh_key, coh in (("C1L", "Lee2019"), ("C1D", "Dreyer2023")):
    for grp, cells in (("cells", ("W500|TSLR", "W500|TSSVM", "W1000|TSLR", "W1000|TSSVM", "W500|TSMLP")),
                       ("identity_dominated_reference_cells", ("W500|TS1NN", "W1000|TS1NN"))):
        for cell in cells:
            route, dec = cell.split("|")
            x = get(coh_key, ["C3", grp, cell])
            e = x["leaky"]["error"]
            pl = [r for r in pb if r["source"] == AGG[coh_key] and r["key_path"] == f"/C3/{grp}/{cell}/leaky/error/mean"]
            check(len(pl) == 1, f"V19b {coh} {cell}: {len(pl)} plotted rows")
            vals = [100 * e["mean"], 100 * e["lo"], 100 * e["hi"]]
            drawn = "tick"
            if pl:
                check(close(vals[0], float(pl[0]["source_point"])), f"V19b {coh} {cell}: aggregate differs from plotted ledger")
                drawn = "arrow" if "beyond the axis" in pl[0]["quantity"] else "tick"
            s, shown = ci_tex(*vals)
            check(displayed_ok(shown, vals), f"V19b {coh} {cell}: display")
            if grp != "cells" or x.get("excluded_as_identity_dominated"):
                dom = "excluded (identity-dominated)"
            else:
                check("recovered" in x, f"V19b {coh} {cell}: no recovery verdict in the source")
                dom = "recovered" if x.get("recovered") else "not recovered"
            v19b_rows.append(f"{coh} & {route} & {REF[route]} & {DEC[dec]} & {e['n']} & {s} & {drawn} & {dom} \\\\")
            v19b_tsv.append([coh, route, REF[route], DEC[dec], e["n"], *map(repr, vals), *shown, drawn, dom,
                             ptr(coh_key, ["C3", grp, cell, "leaky", "error"])])
check(len(v19b_rows) == 14, f"V19b: {len(v19b_rows)} rows")

# ===================================================================================================== write
HEAD = "% Generated by R23E/scripts/r23e_tables.py from committed cohort-level aggregates (key paths in R23E/tables); do not edit by hand\n"
if FAIL:
    print("FAIL\n" + "\n".join(FAIL))
    sys.exit(1)
outs = {"tab_s_estar_s2only.tex": v16_rows, "tab_s_fig4a_inflation.tex": v19a_rows, "tab_s_fig4b_leaky.tex": v19b_rows}
for name, rows in outs.items():
    (MS / "tables" / name).write_text(HEAD + "\n".join(rows) + "\n", encoding="utf-8")
(E / "tables").mkdir(exist_ok=True)
for name, head, rows in (
        ("T_V16_estar_s2only.tsv", ["cohort", "route", "reference", "decoder", "stage", "n", "dose", "refits",
                                    "point_pp", "lo_pp", "hi_pp", "shown_point", "shown_lo", "shown_hi",
                                    "n_identity_dominated", "key_path"], v16_tsv),
        ("T_V19a_fig4a_inflation.tsv", ["cohort", "status", "route", "reference", "decoder", "n", "tau_pp", "shown_tau",
                                        "point_pp", "lo_pp", "hi_pp", "shown_point", "shown_lo", "shown_hi",
                                        "inflation_key_path", "tau_key_path"], v19a_tsv),
        ("T_V19b_fig4b_classical_leaky.tsv", ["cohort", "route", "reference", "decoder", "n", "point_pp", "lo_pp", "hi_pp",
                                              "shown_point", "shown_lo", "shown_hi", "drawn_as", "cell_status", "key_path"],
         v19b_tsv)):
    with open(E / "tables" / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
qa = {"label": "R23E same-agent numerical table verification (aggregate read-back, not independent reproduction)",
      "rows": {"V16": len(v16_rows), "V19a": len(v19a_rows), "V19b": len(v19b_rows)},
      "checks": ["each value read by explicit key path from a committed aggregate",
                 "each value equal (rel. 1e-9) to the R23D plotted-value ledger of the figure that shows it",
                 "each displayed value within half a unit of its last printed decimal and sign-preserving",
                 "row counts: 26 S2-only rows (20 weak-leak + 6 network), 24 Figure 4a rows, 14 classical Figure 4b rows"],
      "failures": FAIL,
      "aggregate_sha256": {k: hashlib.sha256((ROOT / v).read_bytes()).hexdigest() for k, v in AGG.items()},
      "plotted_ledger_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (PLOT_REC, PLOT_S2)},
      "min_decimals": 3,
      "decimals_used": sorted({len(s.split(".")[1]) for r in v16_tsv + v19b_tsv for s in r[11 if r in v16_tsv else 8:][:3]}
                              | {len(s.split(".")[1]) for r in v19a_tsv for s in [r[7], *r[11:14]]})}
(E / "qa").mkdir(exist_ok=True)
(E / "qa" / "numerical_table_verification.json").write_text(json.dumps(qa, indent=1) + "\n", encoding="utf-8")
print(json.dumps(qa["rows"]), "decimals", qa["decimals_used"], "PASS")
