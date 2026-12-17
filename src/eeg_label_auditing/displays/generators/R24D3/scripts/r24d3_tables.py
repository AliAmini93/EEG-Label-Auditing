#!/usr/bin/env python3
"""R24D-3: manuscript-facing table bodies that are new in this revision.

  manuscript/tables/tab_e1_pairings.tex   main Table 6: the N2000 matched comparison under three pairings of
                                          statistics (planned E1-P, Holm 14; RA-1 LD-HTc vs IRL rho, Holm 7, post
                                          outcome; S8 common HTc, Holm 7). Source: R24D2/results/RA1_contrasts.tsv.
                                          The E1-P and S8 rows are asserted equal, value by value, to the frozen
                                          R23B_PLUS/tables/T_E1_families_corrected_unrounded.tsv, and their rounded
                                          strings to the previous table body (git history, tab_e1_primary.tex).
  manuscript/tables/tab_s_hs_weighting.tex Supplementary table: HS-Stroke waveform-flip cells under row and waveform
                                          weighting. Source: R24D2/results/RA3_waveform_weighting.tsv.
  manuscript/tables/tab_s_reruns.tex      Supplementary table: ShallowConvNet values across the numerical reruns.
                                          Sources: R24D1_V2/results/D1_FAMILIES.tsv, D1_DETECTIONS.tsv, D1_RECOVERY.tsv.

Aggregates only; every displayed cell is recorded with its source key in R24D3/tables/TABLE_SOURCES.tsv.
Run from the repository root (see r24d3_common.py).
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r24d3_common as c  # noqa: E402

P = c.PKG_REL
SRC_RA1 = P + "R24D2/results/RA1_contrasts.tsv"
SRC_FROZEN = P + "R23B_PLUS/tables/T_E1_families_corrected_unrounded.tsv"
SRC_RA3 = P + "R24D2/results/RA3_waveform_weighting.tsv"
SRC_FAM = P + "R24D1_V2/results/D1_FAMILIES.tsv"
SRC_DET = P + "R24D1_V2/results/D1_DETECTIONS.tsv"
SRC_REC = P + "R24D1_V2/results/D1_RECOVERY.tsv"
PIN = "ebfe5009e98bd3580999676fbde6dbcf52adbfd0"   # mission pin (previous table body read from git)

DEC = [("classical", "MDM", "MDM"), ("classical", "CSPLDA", "CSP+LDA"), ("classical", "TSLR", "TS+LR"),
       ("classical", "TSSVM", "TS+SVM"), ("classical", "TS1NN", "TS+1NN"), ("network", "EEGNet", "EEGNet"),
       ("network", "Shallow", "ShallowConvNet")]
SOURCES = []


def rec(table, cell, value, source, key):
    SOURCES.append({"table": table, "cell": cell, "displayed": value, "source": source, "key": key})


# ----------------------------------------------------------------------------------------------- main Table 6
def e1_pairings():
    ra1 = c.tsv(SRC_RA1)
    frozen = {(r["family"], r["contrast"]): r for r in c.tsv(SRC_FROZEN)}
    blocks = [("E1-P", "LD", "IRL", 14, "(a) Planned statistics: LD ratio contrast, IRL $\\hat\\rho_r$; Holm over 14"),
              ("RA-1", "LD_HTc", "IRL", 7, "(b) LD scored with HTc, IRL $\\hat\\rho_r$; added after the outcomes; Holm over 7"),
              ("S8", "LD_HTc", "IRL_HTc", 7, "(c) Both scored with HTc (planned secondary); Holm over 7")]
    lines, n_sig = [], {}
    for bi, (fam, a, b, m, title) in enumerate(blocks):
        if bi:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        n_sig[fam] = 0
        for f, d, name in DEC:
            rows = [r for r in ra1 if r["family"].startswith(fam) and r["decoder"] == d and r["arm_A"] == a
                    and r["arm_B"] == b and r["route"] == "N2000" and r["k"] == "10"]
            if len(rows) != 1:
                raise SystemExit(f"{fam} {d}: {len(rows)} rows")
            r = rows[0]
            if int(r["n"]) != 83 or int(r["holm_m"]) != m or r["dropped_missing"] not in ("0", "0.0"):
                raise SystemExit(f"{fam} {d}: n/m/missing mismatch")
            if r["guard_A_failed"] != "False" or r["guard_B_failed"] != "False":
                raise SystemExit(f"{fam} {d}: a guard failed")
            dA, dB = int(r["detected_A"]), int(r["detected_B"])
            diff = float(r["diff_B_minus_A"])
            lo, hi = float(r["m10_lo_B_minus_A"]), float(r["m10_hi_B_minus_A"])
            holm = float(r["holm_p"])
            cls = r["classification_m10"]
            if cls not in ("B detects more participants", "unresolved at this budget"):
                raise SystemExit(f"{fam} {d}: unexpected class {cls}")
            if (holm < 0.05) != (cls == "B detects more participants"):
                raise SystemExit(f"{fam} {d}: class and Holm disagree")
            if r["class_same_m8_m10"] != "True":
                raise SystemExit(f"{fam} {d}: method 8/10 class differs")
            n_sig[fam] += holm < 0.05
            if fam in ("E1-P", "S8"):   # frozen cross-check, exact
                key = ("E1-P" if fam == "E1-P" else "S8",
                       f"{f}|N2000|{d}|" + ("LD-IRL" if fam == "E1-P" else "LD_HTc-IRL_HTc"))
                fr = frozen[key]
                pairs = [(-float(fr["diff_A_minus_B"]), diff), (-float(fr["newcombe_method10_v1_hi"]), lo),
                         (-float(fr["newcombe_method10_v1_lo"]), hi), (float(fr["holm_p"]), holm)]
                for x, y in pairs:
                    if abs(x - y) > 1e-12:
                        raise SystemExit(f"{fam} {d}: RA1 vs frozen {x} != {y}")
                if (int(fr["both"]) + int(fr["A_only"]), int(fr["both"]) + int(fr["B_only"])) != (dA, dB):
                    raise SystemExit(f"{fam} {d}: counts differ from frozen")
            cells = [name, f"{dA} ({dA / 83:.3f})", f"{dB} ({dB / 83:.3f})", f"{r['A_only']}/{r['B_only']}",
                     c.ci(diff, lo, hi), c.pfmt(holm), f"{r['guard_A_rejections']}/{r['guard_B_rejections']}",
                     "IRL more" if holm < 0.05 else "unresolved"]
            lines.append(" & ".join(cells) + " \\\\")
            key = f"{r['family']}|{d}"
            for lab, v in zip(["LD n", "IRL n", "discordant", "IRL-LD [CI]", "Holm p", "guards", "decision"], cells[1:]):
                rec("tab_e1_pairings", f"{fam}|{name}|{lab}", v, SRC_RA1, key)
    if n_sig != {"E1-P": 6, "RA-1": 3, "S8": 2}:
        raise SystemExit(f"Holm-significant counts {n_sig}")
    # rounded strings of the planned and common-HTc blocks equal the previous table body (pin)
    with open(os.path.join(c.ROOT, "_reference", "tab_e1_primary.tex"), encoding="utf-8") as fh:   # PORT: was git show PIN:...
        old = fh.read().splitlines()[1:]
    new_a = [ln for ln in lines if ln.count("&") == 7][:7]
    new_c = [ln for ln in lines if ln.count("&") == 7][14:21]
    for o, na, nc in zip(old, new_a, new_c):
        oc = [x.strip() for x in o.rstrip("\\ ").split("&")]
        ac = [x.strip() for x in na.rstrip("\\ ").split("&")]
        cc = [x.strip() for x in nc.rstrip("\\ ").split("&")]
        if oc[0] != ac[0] or oc[1:4] != ac[1:3] + [ac[4]] or oc[4] != ac[5] or oc[6] != cc[4] or oc[7] != cc[5]:
            raise SystemExit(f"rounded values differ from the previous table:\n{o}\n{na}\n{nc}")
    c.write_tex("tab_e1_pairings.tex", lines, "Generated by R24D3/scripts/r24d3_tables.py from R24D2/results/"
                "RA1_contrasts.tsv (E1-P and S8 rows asserted equal to the frozen family table); do not edit by hand")
    return n_sig


# ----------------------------------------------------------------------------------------------- HS-Stroke weighting
def hs_weighting():
    rows = c.tsv(SRC_RA3)
    W_ROW, W_WAVE = "equal_row_historical", "equal_waveform[n_conf_wave]"

    def get(cell, wt, q):
        r = [x for x in rows if x["cell"] == cell and x["weighting"] == wt and x["quantity"] == q]
        if len(r) != 1:
            raise SystemExit(f"{cell} {wt} {q}: {len(r)} rows")
        return r[0]

    # the three clip variants of waveform weighting must agree on every quantity shown
    for cell in ("HR|waveform|TSLR", "HR|waveform|TSSVM"):
        for q in ("reference", "inflation", "tau", "tau_reference_pipeline", "E_star_error", "MIX_error"):
            vals = {float(get(cell, w, q)["mean"]) for w in ("equal_waveform[n_conf_wave]", "equal_waveform[W]",
                                                              "equal_waveform[n_conf_rows]")}
            if max(vals) - min(vals) > 2e-3:   # E* may differ through the clip count only
                raise SystemExit(f"clip variants differ for {cell} {q}: {vals}")
    spec = [("Leaky score $A_0$ (HR), \\%", "HR", "leaky_a0", W_WAVE),
            ("Reference (HG), \\%", "HR", "reference", W_WAVE),
            ("Inflation $A_0-{}$reference", "HR", "inflation", W_WAVE),
            ("Own-label effect $\\hat\\tau$, waveform flips", "HR", "tau", W_WAVE),
            ("Reference null, pooled ratio", "HG", "own-label contrast pooled_R", "equal_waveform"),
            ("Reference null, RR", "HG", "own-label contrast RR", "equal_waveform"),
            ("Reference null, HTc", "HG", "own-label contrast HTc", "equal_waveform"),
            ("Reference null, HT", "HG", "own-label contrast HT", "equal_waveform"),
            ("$E^\\ast$ error", "HR", "E_star_error", W_WAVE),
            ("MIX error", "HR", "MIX_error", W_WAVE)]
    lines = []
    for label, route, q, wwave in spec:
        for dec, dname in (("TSLR", "TS+LR"), ("TSSVM", "TS+SVM")):
            cell = f"{route}|waveform|{dec}"
            r0, r1 = get(cell, W_ROW, q), get(cell, wwave, q)
            vals = []
            for r in (r0, r1):
                m, lo, hi = (float(r[k]) * 100 for k in ("mean", "lo", "hi"))
                if q in ("leaky_a0", "reference"):   # accuracies, % (unsigned)
                    vals.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
                else:
                    vals.append(c.ci(m, lo, hi, 2))
            lines.append(f"{label if dec == 'TSLR' else ''} & {dname} & {vals[0]} & {vals[1]} \\\\")
            rec("tab_s_hs_weighting", f"{label}|{dname}|rows", vals[0], SRC_RA3, f"{cell}|{W_ROW}|{q}")
            rec("tab_s_hs_weighting", f"{label}|{dname}|waveforms", vals[1], SRC_RA3, f"{cell}|{wwave}|{q}")
    # guard-rail facts used in the text: margin +-1 pp for the reference nulls
    inside = {}
    for dec in ("TSLR", "TSSVM"):
        for est in ("pooled_R", "RR", "HTc", "HT"):
            for wt in (W_ROW, "equal_waveform"):
                r = get(f"HG|waveform|{dec}", wt, f"own-label contrast {est}")
                inside[(dec, est, wt)] = float(r["lo"]) >= -0.01 and float(r["hi"]) <= 0.01
    expect = {("pooled_R", W_ROW): False, ("pooled_R", "equal_waveform"): True, ("RR", "equal_waveform"): True,
              ("HTc", W_ROW): True, ("HTc", "equal_waveform"): True, ("HT", W_ROW): False,
              ("HT", "equal_waveform"): False}
    for (est, wt), v in expect.items():
        got = {inside[(d, est, wt)] for d in ("TSLR", "TSSVM")}
        if est == "pooled_R" and wt == W_ROW:
            ok = got != {True}          # at least one decoder outside under row weighting (frozen reading)
        else:
            ok = got == {v}
        if not ok:
            raise SystemExit(f"margin reading changed for {est} {wt}: {got}")
    for dec, waves in (("TSLR", (5.60, 2.69)), ("TSSVM", (9.29, 4.38))):
        t = float(get(f"HR|waveform|{dec}", W_WAVE, "tau")["mean"]) * 100
        h = float(get(f"HR|waveform|{dec}", W_WAVE, "inflation")["mean"]) * 100
        if round(t, 2) != waves[0] or round(h, 2) != waves[1]:
            raise SystemExit(f"{dec}: waveform values {t:.4f} {h:.4f} differ from the text")
    c.write_tex("tab_s_hs_weighting.tex", lines, "Generated by R24D3/scripts/r24d3_tables.py from R24D2/results/"
                "RA3_waveform_weighting.tsv; do not edit by hand")


# ----------------------------------------------------------------------------------------------- network reruns
HIST, DETF, TF = ("DEF55A", "DEF55B", "DEFHIST", "DEF30"), ("DET55", "DET30"), ("DTF55",)


def reruns():
    fam = [r for r in c.tsv(SRC_FAM) if r["realization"] == "R0" or r["replaced_networks"] == "Shallow"]
    det = [r for r in c.tsv(SRC_DET) if r["net"] == "Shallow"]
    recov = [r for r in c.tsv(SRC_REC) if r["net"] == "Shallow" and
             (r["realization"] == "R0" or r["replaced_networks"] == "Shallow")]

    def one(rows, **kw):
        out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
        if len(out) != 1:
            raise SystemExit(f"{kw}: {len(out)} rows")
        return out[0]

    def span(vals, fmt):
        if isinstance(vals[0], (bool, str)):   # categorical: each displayed value with its count of reruns
            shown = [fmt(v) for v in vals]
            uniq = sorted(set(shown), key=shown.index)
            if len(uniq) == 1:
                return uniq[0] if len(vals) == 1 else f"{uniq[0]} (all {len(vals)})"
            return "; ".join(f"{u} ({shown.count(u)})" for u in uniq)
        lo, hi = min(vals), max(vals)
        return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)} to {fmt(hi)}"

    def row(label, getter, fmt, note_src):
        cols = [fmt(getter("R0"))]
        for group in (HIST, DETF, TF):
            cols.append(span([getter(z) for z in group], fmt))
        rec("tab_s_reruns", label, " | ".join(cols), note_src, "R0; " + "; ".join(HIST + DETF + TF))
        return f"{label} & " + " & ".join(cols) + " \\\\"

    lines = []
    fam_e1 = lambda z: one(fam, realization=z, family="E1-P k=10 (Holm-14)", decoder="Shallow", route="N2000",  # noqa: E731
                           arm_A="LD", arm_B="IRL")
    lines.append(row("N2000, LD / IRL participants flagged", lambda z: (int(fam_e1(z)["detected_A"]),
                     int(fam_e1(z)["detected_B"])), lambda v: f"{v[0]} / {v[1]}", SRC_FAM))
    lines.append(row("N2000, LD vs IRL, Holm $p$ (over 14)", lambda z: float(fam_e1(z)["holm_p"]), c.pfmt, SRC_FAM))
    fam_s8 = lambda z: one(fam, realization=z, family="S8 HTc k=10 (Holm-7)", decoder="Shallow", route="N2000")  # noqa: E731
    lines.append(row("N2000, LD-HTc / IRL-HTc flagged", lambda z: (int(fam_s8(z)["detected_A"]),
                     int(fam_s8(z)["detected_B"])), lambda v: f"{v[0]} / {v[1]}", SRC_FAM))
    g = lambda z, route, arm, k, field: one(det, realization=z, route=route, arm=arm, k=k)[field]  # noqa: E731
    lines.append(row("G500 LD guard ($k=10$), upper null-mean limit, pp (fails below 0)",
                     lambda z: float(g(z, "G500", "LD", "10", "mean_hi")), lambda v: f"${v * 100:+.4f}$", SRC_DET))
    lines.append(row("G500 LD guard ($k=10$), failed", lambda z: g(z, "G500", "LD", "10", "guard_failed") == "True",
                     lambda v: "yes" if v else "no", SRC_DET))
    lines.append(row("\\Sempty{} IRL guard ($k=10$), false rejections of 83 (fails at 9 or more)",
                     lambda z: int(g(z, "S0", "IRL", "10", "detected")), str, SRC_DET))
    lines.append(row("G2000 IRL guard ($k=2$), lower null-mean limit, pp (fails above 0)",
                     lambda z: float(g(z, "G2000", "IRL", "2", "mean_lo")), lambda v: f"${v * 100:+.3f}$", SRC_DET))
    for route, lab in (("G2000", "G2000"), ("G500", "G500"), ("S0", "\\Sempty")):
        lines.append(row(f"PERM-F null mean, {lab}, pp", lambda z, rt=route: float(g(z, rt, "PERMF", "10", "mean_stat")),
                         lambda v: f"${v * 100:+.2f}$", SRC_DET))
    rc = lambda z, route, field: float(one(recov, realization=z, route=route)[field])  # noqa: E731
    for route in ("W500", "N2000"):
        for field, lab in (("tau", "$\\hat\\tau$"), ("inflation", "inflation"), ("E_star_error", "$E^\\ast$ error"),
                           ("MIX_error", "MIX error")):
            lines.append(row(f"{route}, {lab}, pp", lambda z, rt=route, f_=field: rc(z, rt, f_),
                             lambda v: f"${v * 100:+.2f}$", SRC_REC))
    lines.append(row("W500, identity-dominated participants", lambda z: int(rc(z, "W500", "n_identity_dominated")),
                     str, SRC_REC))
    lines.append(row("N2000, bracket share", lambda z: rc(z, "N2000", "bracket_share"), lambda v: f"{v:.3f}", SRC_REC))
    # recovery flags never change
    for z in ("R0",) + HIST + DETF + TF:
        for route in ("W500", "N2000"):
            r = one(recov, realization=z, route=route)
            if (r["E_star_recovered"], r["interval_contradicted"], r["tau_supported"]) != ("False", "False", "True"):
                raise SystemExit(f"recovery flags differ in {z} {route}")
    # budget-family classes that change (S1)
    s1 = lambda z, k, route, a, b: one(fam, realization=z, family=f"S1 k={k}", decoder="Shallow", route=route,  # noqa: E731
                                       arm_A=a, arm_B=b)["classification_m10"]
    short = {"B detects more participants": "second more",
             "B rejects more; B's guard failed: not interpretable as sensitivity": "PERM-F rejects more, guard failed",
             "unresolved at this budget": "unresolved", "no material difference (+/-10 points)": "no material difference"}
    for z in ("R0",) + HIST + DETF + TF:
        for k_, rt, a_, b_ in (("2", "W500", "LD", "PERMF"), ("10", "S", "LD", "IRL")):
            if s1(z, k_, rt, a_, b_) not in short:
                raise SystemExit(f"unmapped class {s1(z, k_, rt, a_, b_)!r}")
    lines.append(row("W500, LD vs PERM-F ($k=2$), class", lambda z: s1(z, "2", "W500", "LD", "PERMF"),
                     lambda v: short[v], SRC_FAM))
    for z in ("R0",) + HIST + DETF + TF:
        if s1(z, "10", "S", "LD", "IRL") != s1(z, "10", "S", "LD", "PERMF"):
            raise SystemExit(f"S-route classes differ in {z}")
    lines.append(row("S, LD vs IRL and LD vs PERM-F ($k=10$), class", lambda z: s1(z, "10", "S", "LD", "IRL"),
                     lambda v: short[v], SRC_FAM))
    c.write_tex("tab_s_reruns.tex", lines, "Generated by R24D3/scripts/r24d3_tables.py from R24D1_V2/results "
                "(D1_FAMILIES, D1_DETECTIONS, D1_RECOVERY; ShallowConvNet, Dreyer2023); do not edit by hand")


SRC_NOISE = P + "R24D1_V2/results/D1_NOISE_SHARE.tsv"


def noise_share():
    """Noise share (DEF55A vs DEF55B, historical mode) per route and statistic, ShallowConvNet; the reported value is
    rho_gate (the larger of the pooled and participant-mean definitions) with its bootstrap 95% interval."""
    rows = c.tsv(SRC_NOISE)
    seen, lines = {}, []
    for r in rows:
        key = (r["net"], r["route"], r["arm"])
        if key in seen and seen[key] != r:
            raise SystemExit(f"duplicate noise-share rows differ for {key}")
        seen[key] = r
    arms = ("LD", "IRL", "PERMF", "LD_HTc", "IRL_HTc")
    for route, lab in (("N2000", "N2000"), ("G2000", "G2000"), ("W500", "W500"), ("G500", "G500"), ("S", "S"),
                       ("S0", "\\Sempty")):
        cells = []
        for arm in arms:
            r = seen[("Shallow", route, arm)]
            if (r["a"], r["b"], r["participants"]) != ("DEF55A", "DEF55B", "83"):
                raise SystemExit(f"noise share {route} {arm}: unexpected pair")
            v, lo, hi = float(r["rho_gate"]), float(r["rho_gate_boot_lo"]), float(r["rho_gate_boot_hi"])
            if abs(v - max(float(r["rho"]), float(r["rho_mean"]))) > 1e-12:
                raise SystemExit(f"rho_gate is not the larger definition for {route} {arm}")
            if (v > 0.10) != (r["above_limit"] == "True"):
                raise SystemExit(f"above_limit inconsistent for {route} {arm}")
            txt = f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
            cells.append(f"\\textbf{{{txt}}}" if v > 0.10 else txt)
            rec("tab_s_noise_share", f"{route}|{arm}", txt, SRC_NOISE, f"Shallow|{route}|{arm}|DEF55A-DEF55B|rho_gate")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    for (route, arm), want in ((("G500", "LD"), "0.098"), (("S", "LD"), "0.110"), (("S0", "LD"), "0.140"),
                               (("G500", "LD_HTc"), "0.186")):
        if f"{float(seen[('Shallow', route, arm)]['rho_gate']):.3f}" != want:
            raise SystemExit(f"noise share {route} {arm} differs from the text")
    c.write_tex("tab_s_noise_share.tex", lines, "Generated by R24D3/scripts/r24d3_tables.py from R24D1_V2/results/"
                "D1_NOISE_SHARE.tsv (ShallowConvNet, DEF55A vs DEF55B); do not edit by hand")


def guard_oc():
    """Operating characteristic of the count criterion of the guard (pure binomial algebra, no data): the guard fails
    when the Clopper-Pearson 95% lower limit of the false-rejection share exceeds 0.05; pass probability when the true
    false-rejection rate is p. Cohort sizes are those of the paper (Dreyer2023, Lee2019 54 and 40, DEAP, HS-Stroke)."""
    from scipy.stats import beta, binom
    lines = []
    expect = {83: (9, 0.549), 54: (7, 0.707), 40: (6, 0.794), 32: (5, 0.789), 14: (4, 0.956)}
    for n in (83, 54, 40, 32, 14):
        f = next(f for f in range(1, n + 1) if beta.ppf(0.025, f, n - f + 1) > 0.05)
        probs = [binom.cdf(f - 1, n, p) for p in (0.05, 0.10, 0.15, 0.20)]
        if (f, round(probs[1], 3)) != expect[n]:
            raise SystemExit(f"guard OC for n={n}: {f}, {probs[1]:.4f}")
        cells = [str(n), str(f), f"{f / n:.3f}"] + [f"{x:.3f}" for x in probs]
        lines.append(" & ".join(cells) + " \\\\")
        rec("tab_s_guard_oc", f"n={n}", " | ".join(cells), "closed form (scipy.stats beta/binom)", "CP lower > 0.05")
    c.write_tex("tab_s_guard_oc.tex", lines, "Generated by R24D3/scripts/r24d3_tables.py (exact binomial "
                "computation, no data); do not edit by hand")


def main():
    guard_oc()
    n_sig = e1_pairings()
    hs_weighting()
    reruns()
    noise_share()
    out = os.path.join(c.OUT, "tables", "TABLE_SOURCES.tsv")
    for s in SOURCES:
        s["source_sha256"] = c.sha256(s["source"]) if s["source"].startswith("publication/") else "NA"
    c.write_tsv(out, SOURCES, ["table", "cell", "displayed", "source", "key", "source_sha256"])
    print(f"tables written; Holm-significant per block {n_sig}; {len(SOURCES)} cells recorded in {c.rel(out)}")


if __name__ == "__main__":
    main()
