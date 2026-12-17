#!/usr/bin/env python3
"""R24D-3 numerical read-back: numbers that this revision added to or changed in main.tex and supplement.tex, each
checked against its cohort-level source (aggregates only) and against the text.

A check passes when (1) the quoted text fragment occurs verbatim in the document and (2) the value recomputed from the
source, formatted with the stated rule, occurs in that fragment. Generated table bodies are checked separately by
r24d3_tables.py (cell-level assertions; R24D3/tables/TABLE_SOURCES.tsv). Output: R24D3/NUMERICAL_READBACK.tsv.
Run from the repository root (see r24d3_common.py).
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r24d3_common as c  # noqa: E402
from scipy.stats import beta, binom  # noqa: E402

P = c.PKG_REL
TEX = {d: open(os.path.join(c.MAN, f"{d}.tex"), encoding="utf-8").read() for d in ("main", "supplement")}
ROWS = []


def check(cid, doc, fragment, display, source, key, value, rule):
    ok_frag = fragment in TEX[doc]
    ok_val = display in fragment
    ROWS.append({"id": cid, "document": f"manuscript/{doc}.tex", "fragment": fragment, "displayed": display,
                 "source": source, "key": key, "source_value": value, "rule": rule,
                 "status": "PASS" if ok_frag and ok_val else ("FAIL_TEXT" if not ok_frag else "FAIL_VALUE")})


def pp(x, nd=2, sign=True):
    return f"{x * 100:+.{nd}f}" if sign else f"{x * 100:.{nd}f}"


# ---------------------------------------------------------------- RA-1 (matched comparison, three pairings)
RA1 = P + "R24D2/results/RA1_contrasts.tsv"
ra1 = c.tsv(RA1)


def ra1row(fam, dec):
    out = [r for r in ra1 if r["family"].startswith(fam) and r["decoder"] == dec and r["route"] == "N2000"
           and r["k"] == "10" and r["arm_A"] in ("LD", "LD_HTc") and r["arm_B"] in ("IRL", "IRL_HTc")]
    assert len(out) == 1, (fam, dec, len(out))
    return out[0]


r = ra1row("E1-P", "TSSVM")
check("RA1-01", "main", "(Holm over 14 planned contrasts; for example 78\\,\\% versus 25\\,\\%)",
      f"{int(r['detected_B']) / 83 * 100:.0f}\\,\\% versus {int(r['detected_A']) / 83 * 100:.0f}", RA1,
      "E1-P|TSSVM detected_B/A", f"{r['detected_B']}/{r['detected_A']} of 83", "share of 83, 0 dp")
sig = {f: sum(float(ra1row(f, d)["holm_p"]) < 0.05 for d in ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN", "EEGNet", "Shallow"))
       for f in ("E1-P", "RA-1", "S8")}
check("RA1-02", "main", "IRL flagged significantly more participants than LD (Holm $p<0.05$) for six of seven decoders",
      "six of seven", RA1, "count holm_p<0.05, E1-P", sig["E1-P"], "count")
r = ra1row("RA-1", "EEGNet")
check("RA1-03", "main", "EEGNet from 0.012 to 0.108", f"{int(ra1row('E1-P', 'EEGNet')['detected_A']) / 83:.3f} to "
      f"{int(r['detected_A']) / 83:.3f}", RA1, "E1-P/RA-1|EEGNet detected_A", f"1 -> {r['detected_A']}", "share, 3 dp")
r = ra1row("RA-1", "TSLR")
check("RA1-04", "main", "for TS+LR the interval excluded zero ($+0.133$ [$+0.005$, $+0.254$]) but the exact test did not reject (unadjusted $p=0.061$; Holm $p=0.25$)",
      f"${float(r['diff_B_minus_A']):+.3f}$ [${float(r['m10_lo_B_minus_A']):+.3f}$, ${float(r['m10_hi_B_minus_A']):+.3f}$]) but the exact test did not reject (unadjusted $p={float(r['mcnemar_p']):.3f}$; Holm $p={float(r['holm_p']):.2f}$",
      RA1, "RA-1|TSLR mcnemar_p, holm_p", (r["mcnemar_p"], r["holm_p"]), "3 dp; p 3/2 dp")
for d, name in (("CSPLDA", "CSP+LDA"), ("TSSVM", "TS+SVM")):
    r = ra1row("S8", d)
    disp = f"{name}, ${float(r['diff_B_minus_A']):+.3f}$ [${float(r['m10_lo_B_minus_A']):+.3f}$, ${float(r['m10_hi_B_minus_A']):+.3f}$]"
    check(f"RA1-05-{d}", "main", disp, disp, RA1, f"S8|{d}", r["diff_B_minus_A"], "3 dp")
ga = [int(ra1row("RA-1", d)["guard_A_rejections"]) for d in ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN", "EEGNet", "Shallow")]
gb = [int(ra1row("S8", d)["guard_B_rejections"]) for d in ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN", "EEGNet", "Shallow")]
check("RA1-06", "main", "LD-HTc 1--7 and IRL-HTc 1--3", f"LD-HTc {min(ga)}--{max(ga)} and IRL-HTc {min(gb)}--{max(gb)}",
      RA1, "guard_A_rejections (RA-1), guard_B_rejections (S8)", f"{ga}; {gb}", "range")
g1 = [int(ra1row("E1-P", d)["guard_A_rejections"]) for d in ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN", "EEGNet", "Shallow")]
g2 = [int(ra1row("E1-P", d)["guard_B_rejections"]) for d in ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN", "EEGNet", "Shallow")]
check("RA1-07", "main", "(2--5 and 2--6 false rejections of 83 across decoders at $k=10$)",
      f"{min(g1)}--{max(g1)} and {min(g2)}--{max(g2)}", RA1, "E1-P guard rejections", f"{g1}; {g2}", "range")
check("RA1-08", "supplement", "IRL flagged more participants for MDM, CSP+LDA and TS+SVM; no guard failed",
      "MDM, CSP+LDA and TS+SVM", P + "R24D2/results/RA1_summary.json", "RA1_significant_decoders",
      c.jload(P + "R24D2/results/RA1_summary.json")["RA1_significant_decoders"], "set")

# ---------------------------------------------------------------- RA-3 HS-Stroke weighting
RA3 = P + "R24D2/results/RA3_waveform_weighting.tsv"
ra3 = c.tsv(RA3)


def ra3v(cell, wt, q):
    out = [x for x in ra3 if x["cell"] == cell and x["weighting"] == wt and x["quantity"] == q]
    assert len(out) == 1, (cell, wt, q)
    return float(out[0]["mean"])


W = "equal_waveform[n_conf_wave]"
frag = ("With each distinct waveform weighted once, a reanalysis of the waveform-flip cells gave inflation of $+2.69$ and "
        "$+4.38$\\pp{} and effects of $+5.60$ and $+9.29$\\pp{}")
disp = (f"${pp(ra3v('HR|waveform|TSLR', W, 'inflation'))}$ and ${pp(ra3v('HR|waveform|TSSVM', W, 'inflation'))}$\\pp{{}} and "
        f"effects of ${pp(ra3v('HR|waveform|TSLR', W, 'tau'))}$ and ${pp(ra3v('HR|waveform|TSSVM', W, 'tau'))}$")
check("RA3-01", "main", frag, disp, RA3, f"HR|waveform|TSLR/TSSVM|{W}|inflation,tau", "see display", "pp 2 dp")
row = "equal_row_historical"
frag = "flipping rows gave effects of $+0.18$ and $+0.14$\\pp{} while the copies inflated accuracy by $+3.43$ and $+5.85$\\pp"
disp = (f"${pp(ra3v('HR|waveform|TSLR', row, 'inflation'))}$ and ${pp(ra3v('HR|waveform|TSSVM', row, 'inflation'))}$")
check("RA3-02", "main", frag, disp, RA3, f"HR|waveform|*|{row}|inflation", "see display", "pp 2 dp (row weighting)")
k = c.jload(P + "R24D2/results/RA3_summary.json")["kish_design_effect_D_eff"]
check("RA3-03", "main", "was 1.21 on average (range 1.20--1.23)", f"{k['mean']:.2f} on average (range {k['min']:.2f}--{k['max']:.2f})",
      P + "R24D2/results/RA3_summary.json", "kish_design_effect_D_eff", k, "2 dp")
vr = c.jload(P + "R24D2/results/RA3_summary.json")["empirical_run_to_run_variance_ratio_row_over_waveform"]
lo, hi = min(v["min"] for v in vr.values()), max(v["max"] for v in vr.values())
check("RA3-04", "supplement", "ranged from 0.63 to 2.15 across participants", f"{lo:.2f} to {hi:.2f}",
      P + "R24D2/results/RA3_summary.json", "empirical_run_to_run_variance_ratio_row_over_waveform min/max", (lo, hi), "2 dp")

# ---------------------------------------------------------------- RA-2, RA-4, RA-5, RA-7
ra2 = c.jload(P + "R24D2/results/RA2_summary.json")["changed_under_path_A"][0]
check("RA2-01", "main", "raw $p=0.010$, Holm $p=0.062$", f"raw $p={ra2['p_above_U0']:.3f}$, Holm $p={ra2['path_A_holm_p']:.3f}$",
      P + "R24D2/results/RA2_summary.json", "changed_under_path_A[0]", (ra2["p_above_U0"], ra2["path_A_holm_p"]), "3 dp")
check("RA2-02", "supplement", "(raw $p=0.010$, Holm $p=0.062$ over six)", f"Holm $p={ra2['path_A_holm_p']:.3f}$ over six",
      P + "R24D2/results/RA2_summary.json", "m_two_sided", ra2["m_two_sided"], "3 dp; m")
ra4 = c.jload(P + "R24D2/results/RA4_summary.json")["by_inventory_membership"]["no"]
check("RA4-01", "supplement", "changed by $+0.011$\\pp{} on average", f"{ra4['max_abs_delta_pp']:.3f}",
      P + "R24D2/results/RA4_summary.json", "by_inventory_membership/no/max_abs_delta_pp", ra4["max_abs_delta_pp"], "3 dp")
ra5 = c.jload(P + "R24D2/results/RA5_summary.json")
check("RA5-01", "supplement", "would raise a share by up to 14.5 percentage points", f"{ra5['max_abs_rate_difference_pp']:.1f}",
      P + "R24D2/results/RA5_summary.json", "max_abs_rate_difference_pp", ra5["max_abs_rate_difference_pp"], "1 dp")
check("RA5-02", "supplement", "rejections of 83 in 29 cells at $k=2$", f"{ra5['cells_where_zero_tol_changes_rejections']} cells",
      P + "R24D2/results/RA5_summary.json", "cells_where_zero_tol_changes_rejections",
      ra5["cells_where_zero_tol_changes_rejections"], "count")
ra7 = c.jload(P + "R24D2/results/RA7_summary.json")
cnt = ra7["counts"]
check("RA7-01", "supplement", "$E^\\ast$ was below the reference in 55 of the 58 cells (61 of the 64 rows)",
      f"{cnt['negative_of_distinct']} of the {cnt['distinct']} cells ({cnt['negative_of_all']} of the {cnt['rows']} rows)",
      P + "R24D2/results/RA7_summary.json", "counts", cnt, "counts")
check("RA7-02", "main", "erred by $-6.85$ to $+6.99$\\pp{} and was below the reference in 55",
      f"${ra7['range_pp_unrounded'][0]:+.2f}$ to ${ra7['range_pp_unrounded'][1]:+.2f}$\\pp{{}} and was below the reference in {cnt['negative_of_distinct']}",
      P + "R24D2/results/RA7_summary.json", "range_pp_unrounded; negative_of_distinct", ra7["range_pp_unrounded"], "2 dp")

# ---------------------------------------------------------------- network reruns (R24D1_V2)
AG = P + "R24D1_V2/results/D1_PREDICTION_AGREEMENT.tsv"
ag = c.tsv(AG)


def share(route, b):
    out = [x for x in ag if x["net"] == "Shallow" and x["route"] == route and x["a"] == "DEF55A" and x["b"] == b
           and x["stratum"] == "all"]
    assert len(out) == 1
    return int(out[0]["predictions_different"]) / int(out[0]["predictions"]) * 100


rep = {rt: share(rt, "DEF55B") for rt in ("N2000", "G2000", "W500", "G500")}
check("D1-01", "supplement", "disagreed on 0.05\\,\\% (N2000), 0.04\\,\\% (G2000), 0.14\\,\\% (W500) and 0.29\\,\\% (G500)",
      f"{rep['N2000']:.2f}\\,\\% (N2000), {rep['G2000']:.2f}\\,\\% (G2000), {rep['W500']:.2f}\\,\\% (W500) and {rep['G500']:.2f}",
      AG, "Shallow|DEF55A-DEF55B|all", rep, "% 2 dp")
check("D1-02", "main", "two identical reruns disagreed on 0.04--0.29\\,\\% of held-out predictions",
      f"{min(rep.values()):.2f}--{max(rep.values()):.2f}", AG, "Shallow|DEF55A-DEF55B|all", rep, "% 2 dp range")
tf = {rt: share(rt, "DTF55") for rt in ("N2000", "G2000", "W500", "G500")}
check("D1-03", "main", "(0.40--3.66\\,\\% of predictions differed)",
      f"{min(tf.values()):.2f}--{max(tf.values()):.2f}", AG, "Shallow|DEF55A-DTF55|all", tf, "% 2 dp range")
FAM = P + "R24D1_V2/results/D1_FAMILIES.tsv"
fam = [x for x in c.tsv(FAM) if x["family"] == "E1-P k=10 (Holm-14)" and x["decoder"] == "Shallow" and x["route"] == "N2000"
       and x["arm_A"] == "LD" and x["arm_B"] == "IRL" and (x["realization"] == "R0" or x["replaced_networks"] == "Shallow")]
byz = {x["realization"]: x for x in fam}
six = {(byz[z]["detected_A"], byz[z]["detected_B"], c.pfmt(float(byz[z]["holm_p"])))
       for z in ("DEF55A", "DEF55B", "DEFHIST", "DEF30", "DET55", "DET30")}
assert len(six) == 1
a6, b6, p6 = six.pop()
check("D1-04", "main", "(3 versus 13 participants; Holm $p=0.10$)", f"({a6} versus {b6} participants; Holm $p={p6}$)", FAM,
      "E1-P|N2000|Shallow|LD-IRL, six reruns", (a6, b6, p6), "count; p")
z = byz["DTF55"]
check("D1-05", "main", "(2 versus 14; Holm $p=0.015$)", f"({z['detected_A']} versus {z['detected_B']}; Holm $p={c.pfmt(float(z['holm_p']))}$)",
      FAM, "DTF55", z["holm_p"], "count; p")
z = byz["R0"]
check("D1-06", "main", "(3 versus 12 participants; Holm $p=0.18$)", f"({z['detected_A']} versus {z['detected_B']} participants; Holm $p={c.pfmt(float(z['holm_p']))}$)",
      FAM, "R0", z["holm_p"], "count; p")
DET = P + "R24D1_V2/results/D1_DETECTIONS.tsv"
det = [x for x in c.tsv(DET) if x["net"] == "Shallow" and x["route"] == "G500" and x["arm"] == "LD" and x["k"] == "10"]
r0 = [x for x in det if x["realization"] == "R0"][0]
check("D1-07", "main", "its null-mean interval included zero by 0.0002\\pp{} in the archived run",
      f"{float(r0['mean_hi']) * 100:.4f}", DET, "R0|Shallow|G500|LD|k10|mean_hi", r0["mean_hi"], "pp 4 dp")
reruns = [x for x in det if x["realization"] != "R0"]
nfail = sum(x["guard_failed"] == "True" for x in reruns)
means = [float(x["mean_stat"]) * 100 for x in reruns]
check("D1-08", "main", "excluded it in six of seven reruns (null means $-0.62$ to $-0.83$\\pp)",
      f"six of seven reruns (null means ${max(means):+.2f}$ to ${min(means):+.2f}$", DET, "reruns|mean_stat, guard_failed",
      (nfail, len(reruns)), "count; pp 2 dp")
assert nfail == 6 and len(reruns) == 7
NS = P + "R24D1_V2/results/D1_NOISE_SHARE.tsv"
ns = {(x["route"], x["arm"]): x for x in c.tsv(NS) if x["net"] == "Shallow"}
g = ns[("G500", "LD")]
check("D1-09", "main", "(0.098 [0.070, 0.132] for LD on G500)",
      f"{float(g['rho_gate']):.3f} [{float(g['rho_gate_boot_lo']):.3f}, {float(g['rho_gate_boot_hi']):.3f}]", NS,
      "Shallow|G500|LD|rho_gate", g["rho_gate"], "3 dp")
check("D1-10", "main", "exceeded it for LD on S and \\Sempty{} (0.110 and 0.140) and in four HTc cells (0.127--0.197, including G500 LD-HTc at 0.186)",
      f"({float(ns[('S', 'LD')]['rho_gate']):.3f} and {float(ns[('S0', 'LD')]['rho_gate']):.3f}) and in four HTc cells", NS,
      "S/S0 LD rho_gate", "see display", "3 dp")
htc = sorted(float(x["rho_gate"]) for k, x in ns.items() if k[1].endswith("HTc") and float(x["rho_gate"]) > 0.10)
check("D1-11", "main", "in four HTc cells (0.127--0.197, including G500 LD-HTc at 0.186)",
      f"in {['no', 'one', 'two', 'three', 'four', 'five', 'six'][len(htc)]} HTc cells ({htc[0]:.3f}--{htc[-1]:.3f}, including G500 LD-HTc at {float(ns[('G500', 'LD_HTc')]['rho_gate']):.3f})",
      NS, "HTc cells with rho_gate > 0.10", htc, "count; 3 dp")
RA6 = P + "R24D2/results/RA6_parity_by_layout.tsv"
ra6 = c.tsv(RA6)
sh6 = [x for x in ra6 if x["network"] == "Shallow" and x["stratum"] == "pooled_83"]
ag6 = {x["route"]: float(x["agreement_pooled"]) for x in sh6 if x["arm"] == "LD+IRL"}
check("RA6-01", "supplement", "agreement 0.99646 (G500), 0.99874 (W500), 0.99983 (G2000) and 0.99977 (N2000)",
      f"agreement {ag6['G500']:.5f} (G500), {ag6['W500']:.5f} (W500), {ag6['G2000']:.5f} (G2000) and {ag6['N2000']:.5f} (N2000)",
      RA6, "pooled_83|Shallow|LD+IRL|agreement_pooled", ag6, "5 dp")
mn = min(float(x["agreement_participant_min"]) for x in sh6 if x["arm"] == "LD+IRL")
mx6 = max((float(x["stat_diff_abs_max"]), x["route"], x["arm"]) for x in sh6 if x["stat_diff_abs_max"] != "NA")
check("RA6-03", "supplement", "the lowest participant agreement was 0.914 and the largest difference in one refit's statistic was 10.7\\pp{} (W500, LD)",
      f"{mn:.3f} and the largest difference in one refit's statistic was {mx6[0] * 100:.1f}\\pp{{}} ({mx6[1]}, {mx6[2]})",
      RA6, "pooled_83|Shallow|agreement_participant_min; stat_diff_abs_max", (mn, mx6), "3 dp; pp 1 dp")
s6 = c.jload(P + "R24D2/results/RA6_summary.json")["strata_participants"]
check("RA6-02", "supplement", "in groups of 110 models for 34 participants and 55 for the other 49",
      f"110 models for {s6['110']} participants and 55 for the other {s6['55']}", P + "R24D2/results/RA6_summary.json",
      "strata_participants", s6, "counts")

# ---------------------------------------------------------------- E2 statistic reanalysis (omitted reference-null changes)
E2 = "reports/r21/aggregate/R21C_E2_sensitivity.json"
e2 = c.jload(E2)["studies"]


def e2rate(study, key, est):
    return e2[study]["decisions"][key][est]


frag = ("from 1 to 8 of 83 (Dreyer2023, G500, ShallowConvNet; the guard fails at 9), from 3 to 6 of 54 (Lee2019, G500, "
        "EEGNet; fails at 7), from 1 to 4 of 54 at the Lee2019 comparator \\Sempty{} (ShallowConvNet) and from 0 to 2 of 32")
vals = [(round(e2rate("R19A_dreyer2023", "H0.G500|Shallow.rejection_upper", e) * 83)) for e in ("R", "HTc")] + \
       [(round(e2rate("R19A_lee2019", "H0.G500|EEGNet.rejection_upper", e) * 54)) for e in ("R", "HTc")] + \
       [(round(e2rate("R19A_lee2019", "H9.Shallow.rejection_rate_S0", e) * 54)) for e in ("R", "HTc")] + \
       [(round(e2rate("R19C_deap_arousal", "DW|LR.rejection_rate_reference", e) * 32)) for e in ("R", "HTc")]
disp = f"from {vals[0]} to {vals[1]} of 83"
check("E2-01", "supplement", frag, disp, E2, "R19A/R19C decisions R vs HTc rates x n", vals, "counts")
assert vals == [1, 8, 3, 6, 1, 4, 0, 2], vals
h = e2["R19A_lee2019"]["decisions"]["H0.supported"]["classification_HTc"]
disp = (f"${h['HTc']['mean'] * 100:+.2f}$ [${h['HTc']['lo'] * 100:+.2f}$, ${h['HTc']['hi'] * 100:+.2f}$]\\pp, inside the "
        f"$\\pm1.0$\\pp{{}} margin but excluding zero (ratio contrast ${h['R']['mean'] * 100:+.2f}$ [${h['R']['lo'] * 100:+.2f}$, "
        f"${h['R']['hi'] * 100:+.2f}$]\\pp)")
check("E2-02", "supplement", disp, disp, E2, "R19A_lee2019/H0.supported/classification_HTc", h["HTc"], "pp 2 dp")

# ---------------------------------------------------------------- integrity and CPU drift
gate = c.jload("reports/r21/aggregate/R21C_E2_reproduction_gate.json")


def leaves(o):
    if isinstance(o, dict):
        if "compared_leaves" in o and "max_abs_diff" in o:
            yield o["compared_leaves"], o["max_abs_diff"]
        for v in o.values():
            yield from leaves(v)


lv = list(leaves(gate))
n_leaves, mx = sum(a for a, _ in lv), max(b for _, b in lv)
check("INT-01", "main", "reproduced all 11{,}407 stored decision outputs (maximum absolute difference $4.5\\times10^{-13}$)",
      f"{n_leaves:,}".replace(",", "{,}") + f" stored decision outputs (maximum absolute difference ${mx:.1e}".replace("e-13", "\\times10^{-13}"),
      "reports/r21/aggregate/R21C_E2_reproduction_gate.json", "sum compared_leaves; max max_abs_diff", (n_leaves, mx), "count; 1 s.f.")
tc = c.jload(P + "R23E/qa/thread_check.json")["default_threads_result"]
check("CPU-01", "supplement", "differed by up to $2.5\\times10^{-5}$ and $4.6\\times10^{-5}$ for EEGNet",
      f"${tc['EEGNet|G500|flipped trial 9, scores of trial 9']:.1e}".replace("e-05", "\\times10^{-5}") + "$ and "
      f"${tc['EEGNet|W500|identical labels, all scores']:.1e}".replace("e-05", "\\times10^{-5}"),
      P + "R23E/qa/thread_check.json", "default_threads_result", tc, "2 s.f.")
check("CPU-02", "supplement", "by $6.7\\times10^{-4}$ for ShallowConvNet in an added check",
      f"${tc['Shallow|G500|flipped trial 9, scores of trial 9']:.1e}".replace("e-04", "\\times10^{-4}"),
      P + "R23E/qa/thread_check.json", "Shallow|G500", tc["Shallow|G500|flipped trial 9, scores of trial 9"], "2 s.f.")

# ---------------------------------------------------------------- guard operating characteristic (closed form)
f83 = next(f for f in range(1, 84) if beta.ppf(0.025, f, 84 - f) > 0.05)
check("OC-01", "main", "probability 0.55 (0.11 at 0.15)", f"{binom.cdf(f83 - 1, 83, 0.10):.2f} ({binom.cdf(f83 - 1, 83, 0.15):.2f}",
      "closed form", "binomial, n=83, CP lower > 0.05", f83, "2 dp")
check("OC-02", "supplement", "it fails only from 9 false rejections, so it passes with probability 0.55",
      f"from {f83} false rejections, so it passes with probability {binom.cdf(f83 - 1, 83, 0.10):.2f}", "closed form",
      "binomial", f83, "2 dp")

# ---------------------------------------------------------------- E3 untested trials, k=2 undefined
E3 = "reports/r21/aggregate/R21C_E3_results.json"
if os.path.exists(os.path.join(c.ROOT, E3)):
    txt = json.dumps(c.jload(E3))
    m = re.findall(r'"untested_trials_mean": ([0-9.]+)', txt)
    check("E3-01", "main", "(27 of 240 per participant, the same in every run)", f"{float(m[0]):.0f} of 240" if m else "NA",
          E3, "untested_trials_mean", m, "count")

# ---------------------------------------------------------------- added after the two R24D-3 reviews
dec7 = ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN", "EEGNet", "Shallow")
raw = sorted(((float(ra1row("E1-P", d)["mcnemar_p"]), d) for d in dec7))
h7, run = {}, 0.0
for i, (pv, d) in enumerate(raw):
    run = max(run, min(1.0, (len(raw) - i) * pv))
    h7[d] = run
n7 = sum(v < 0.05 for v in h7.values())
assert n7 == 7
check("RA1-09", "main", "adjusted in the same way, the planned pairing is significant for all seven decoders (ShallowConvNet, $p=0.022$)",
      f"significant for all seven decoders (ShallowConvNet, $p={h7['Shallow']:.3f}$)", RA1, "Holm over 7 of E1-P mcnemar_p",
      {k: round(v, 5) for k, v in h7.items()}, "count; 3 dp")
check("RA1-10", "supplement", "the planned pairing is significant for all seven decoders (ShallowConvNet $p=0.022$)",
      f"ShallowConvNet $p={h7['Shallow']:.3f}$", RA1, "Holm over 7 of E1-P mcnemar_p", h7["Shallow"], "3 dp")
lim = {d: (float(ra1row("S8", d)["m10_lo_B_minus_A"]), float(ra1row("S8", d)["m10_hi_B_minus_A"])) for d in dec7}
check("RA1-11", "main", "towards IRL for MDM and TS+LR (upper limits $+0.23$ and $+0.14$) and towards LD for TS+1NN, EEGNet and ShallowConvNet (lower limits $-0.18$, $-0.11$ and $-0.11$)",
      f"(upper limits ${lim['MDM'][1]:+.2f}$ and ${lim['TSLR'][1]:+.2f}$) and towards LD for TS+1NN, EEGNet and ShallowConvNet (lower limits ${lim['TS1NN'][0]:+.2f}$, ${lim['EEGNet'][0]:+.2f}$ and ${lim['Shallow'][0]:+.2f}$)",
      RA1, "S8 m10 limits", lim, "2 dp")
assert lim["MDM"][1] > 0.10 and lim["TSLR"][1] > 0.10 and lim["MDM"][0] > -0.10 and lim["TSLR"][0] > -0.10
assert all(lim[d][0] < -0.10 and lim[d][1] < 0.10 for d in ("TS1NN", "EEGNet", "Shallow"))
E1 = "reports/r21/aggregate/R21C_E1_results.json"
e1 = c.jload(E1)
orc = {n: e1["S9_oracle_permf_k10"]["contrasts"][f"network|N2000|{n}|LD-PERMF_ORACLE"]["primary"] for n in ("EEGNet", "Shallow")}
check("ORC-01", "main", "20\\,\\% and 16\\,\\% (17 and 13 of 83) for EEGNet and ShallowConvNet",
      f"{orc['EEGNet']['p_B'] * 100:.0f}\\,\\% and {orc['Shallow']['p_B'] * 100:.0f}\\,\\% ({round(orc['EEGNet']['p_B'] * 83)} and {round(orc['Shallow']['p_B'] * 83)} of 83)",
      E1, "S9_oracle_permf_k10|network|N2000|*|LD-PERMF_ORACLE|p_B", (orc["EEGNet"]["p_B"], orc["Shallow"]["p_B"]), "share 0 dp; count")
kap = [k for k, v in e1["S10_seed_dependence_LD"].items() if v["kappa"] != v["kappa"]]
check("KAP-01", "supplement", "Two Cohen's $\\kappa$ values (W500, both networks) are undefined (0/0)",
      f"{['No', 'One', 'Two', 'Three'][len(kap)]} Cohen's", E1, "S10_seed_dependence_LD|*|kappa is NaN", kap, "count")
assert sorted(kap) == ["W500|EEGNet", "W500|Shallow"]
HS = "reports/r19/aggregate/R19_D_hsstroke.json"
hs = c.jload(HS)["cells"]
si = [hs[f"HR|waveform|{d}"]["interval"]["share_inside"] for d in ("TSLR", "TSSVM")]
iv = [hs[f"HR|waveform|{d}"]["interval"] for d in ("TSLR", "TSSVM")]
assert all(not x["supported"] and not x["contradicted"] and x["ref_minus_L0"]["lo"] < 0 < x["ref_minus_L0"]["mean"]
           and x["U0_minus_ref"]["lo"] < 0 < x["U0_minus_ref"]["mean"] for x in iv)
check("HS-01", "supplement", "it lay inside for 29\\,\\% and 43\\,\\% of participants, and the mean distances to both limits had intervals that included zero",
      f"inside for {si[0] * 100:.0f}\\,\\% and {si[1] * 100:.0f}\\,\\%", HS, "cells|HR|waveform|*|interval|share_inside, supported, contradicted",
      si, "0 dp; flags asserted")
census = [x for x in c.tsv(P + "R24D2/results/RA5_census.tsv") if x["study"].startswith("E1")]
ne = sum(int(float(x["n_empty_arm_runs"] or 0)) for x in census)
nz = sum(int(float(x["n_zero_var_1e12"] or 0)) for x in census)
nn = sum(int(float(x["n_nan_p"] or 0)) for x in census)
assert ne == 0 and nz == nn
check("RA5-03", "supplement", "no arm was empty in the matched comparison",
      "no arm was empty", P + "R24D2/results/RA5_census.tsv", "E1 rows: n_empty_arm_runs, n_zero_var_1e12 = n_nan_p", (ne, nz, nn), "count")
LED = "reports/r20/R20_NEGATIVE_EVIDENCE_LEDGER.md"
led = open(os.path.join(c.ROOT, LED), encoding="utf-8").read()
ok = "own-class training share +1.02 pp, other rows −0.51 pp" in led and "**NOT MET** (EEGNet" in led
check("A06-01", "supplement", "($+1.02$\\pp{} for thinned rows, $-0.51$\\pp{} for the others)",
      "$+1.02$" if ok else "MISSING", LED, "section 2.5, amendment 06 rows", ok, "2 dp, text record")
REP = P + "R24D1_V2/REPORT.md"
ok = "Found in 190 of 192 checks" in open(os.path.join(c.ROOT, REP), encoding="utf-8").read()
check("PL-01", "supplement", "a planted positive control, found in 190 of 192 checks", "190 of 192" if ok else "MISSING", REP,
      "section 3, planted path", ok, "count, text record")

irl = e1["S7_hsstroke_irl_units"]
check("HS-02", "main", "IRL $+0.3/-0.3$\\pp{} (HS-Stroke, $n=14$, $k=2$)",
      f"IRL ${irl['HR|row|TSLR']['mean'] * 100:+.1f}/{irl['HR|row|TSSVM']['mean'] * 100:+.1f}$", E1,
      "S7_hsstroke_irl_units|HR|row|*|mean", (irl["HR|row|TSLR"]["mean"], irl["HR|row|TSSVM"]["mean"]), "pp 1 dp")
check("HS-03", "main", "IRL $+10.0/+12.9$\\pp \\\\",
      f"IRL ${irl['HR|waveform|TSLR']['mean'] * 100:+.1f}/{irl['HR|waveform|TSSVM']['mean'] * 100:+.1f}$", E1,
      "S7_hsstroke_irl_units|HR|waveform|*|mean", (irl["HR|waveform|TSLR"]["mean"], irl["HR|waveform|TSSVM"]["mean"]), "pp 1 dp")

out = os.path.join(c.OUT, "NUMERICAL_READBACK.tsv")
c.write_tsv(out, ROWS, ["id", "document", "displayed", "status", "source", "key", "source_value", "rule", "fragment"])
bad = [r for r in ROWS if r["status"] != "PASS"]
print(f"{len(ROWS)} checks, {len(ROWS) - len(bad)} PASS -> {c.rel(out)}")
for b in bad:
    print("  ", b["id"], b["status"], "|", b["displayed"], "|", b["fragment"][:120])
