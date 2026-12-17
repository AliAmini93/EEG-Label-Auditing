#!/usr/bin/env python3
"""R24D-3: Figure 2, matched-refit comparison (manuscript \\label{fig:e1}; file figures/fig_matched_comparison).

Panel a is unchanged from R23E/scripts/r23e_fig_matched.py: 21 Clopper-Pearson share elements (7 decoders x LD, IRL,
PERM-F; N2000, k = 10, n = 83) from reports/r21/aggregate/R21C_E1_results.json, cross-checked against
R23B/tables/T_detection_budget_unrounded.tsv, with the G2000 guard status from R23B/tables/T_guard_cells.tsv.

Panel b replaces the former panels b and c. It shows, per decoder, the paired difference IRL - LD in the share flagged
under three pairings of statistics, read from R24D2/results/RA1_contrasts.tsv (column *_B_minus_A, B = IRL arm):
  circle   E1-P  planned primary (LD ratio contrast vs IRL rho), Holm over 14;
  square   RA-1  LD-HTc vs IRL rho, added after the outcomes, Holm over 7;
  diamond  S8    LD-HTc vs IRL-HTc, planned secondary, Holm over 7.
The E1-P and S8 values are asserted equal to the frozen R23B_PLUS/tables/T_E1_families_corrected_unrounded.tsv.
Fill = Holm p < 0.05 (classification "B detects more participants"); bottom half = the unadjusted Newcombe method-10
interval excludes 0 without Holm significance; open = the interval includes 0. One olive-grey colour (contrast family
IRL-LD) for every difference; shape carries the pairing, fill the decision. Every plotted point and limit is read back
from the drawn artist and compared exactly with its source (R24D3/figures/PLOTTED_fig_matched_comparison.tsv).

Run from the repository root (see r24d3_common.py). R23E_DRAFT=<dir> writes previews only.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r24d3_common as c  # noqa: E402

sys.path.insert(0, os.path.join(c.PKG, "R23E", "scripts"))
import r23e_style as st  # noqa: E402

st.RCC = st.RCP = c.OUT
st.setup()
plt = st.plt
C, M, FS, LW, MK = st.C, st.M, st.FS, st.LW, st.MK

SRC_E1 = "reports/r21/aggregate/R21C_E1_results.json"
SRC_BUD = st.REL + "R23B/tables/T_detection_budget_unrounded.tsv"
SRC_GRD = st.REL + "R23B/tables/T_guard_cells.tsv"
SRC_RA1 = st.REL + "R24D2/results/RA1_contrasts.tsv"
SRC_FAM = st.REL + "R23B_PLUS/tables/T_E1_families_corrected_unrounded.tsv"
NAME = "fig_matched_comparison"
DEC = [("classical", "MDM", "MDM"), ("classical", "CSPLDA", "CSP+LDA"), ("classical", "TSLR", "TS+LR"),
       ("classical", "TSSVM", "TS+SVM"), ("classical", "TS1NN", "TS+1NN"), ("network", "EEGNet", "EEGNet"),
       ("network", "Shallow", "ShallowConvNet")]
AUD = [("LD", "LD"), ("IRL", "IRL"), ("PERMF", "PERM-F")]
PAIRINGS = [("E1-P", "LD", "IRL", 14, "o", "planned (Holm over 14)", "LD-IRL"),
            ("RA-1", "LD_HTc", "IRL", 7, "s", "LD with HTc (after outcomes; Holm over 7)", None),
            ("S8", "LD_HTc", "IRL_HTc", 7, "D", "both with HTc (Holm over 7)", "LD_HTc-IRL_HTc")]
N = 83
PAIR = st.pal("contrast_family", "IRL-LD")


def main():
    e1 = st.jload(SRC_E1)
    bud = {(r["family"], r["path"], r["decoder"], r["audit"], r["k"]): r for r in st.tsv(SRC_BUD)}
    grd = {(r["family"], r["reference"], r["decoder"], r["audit"], r["k"]): r for r in st.tsv(SRC_GRD)}
    ra1 = st.tsv(SRC_RA1)
    frozen = {(r["family"], r["contrast"]): r for r in st.tsv(SRC_FAM)}
    guard = {}
    for code, _ in AUD:
        s_ = {grd[(f, "G2000", d, code, "10")]["guard_failed"] for f, d, _ in DEC}
        if len(s_) != 1:
            raise SystemExit(f"guard status of {code} differs across decoders: {s_}")
        guard[code] = s_.pop() == "True"
    if guard != {"LD": False, "IRL": False, "PERMF": True}:
        raise SystemExit(f"unexpected guard pattern {guard}")

    W, H = 160.0, 92.0
    fig = st.figure(W, H)
    top, row_h, gap = H - 32.0, 6.0, 2.6
    ys, y = {}, top - row_h / 2
    for i, (f, d, _) in enumerate(DEC):
        if i == 5:
            y -= gap
        ys[d] = y
        y -= row_h
    bottom = y + row_h / 2
    xa0, wa = 29.0, 54.0
    xb0, wb = 95.0, 62.0
    ax_a = st.axes_mm(fig, xa0, bottom, wa, top - bottom)
    ax_b = st.axes_mm(fig, xb0, bottom, wb, top - bottom)
    for ax in (ax_a, ax_b):
        ax.set_ylim(bottom, top)
        st.clean(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
    ax_a.set_yticks([ys[d] for _, d, _ in DEC])
    ax_a.set_yticklabels([n for _, _, n in DEC])
    ax_b.set_yticks([])
    ax_b.spines["left"].set_visible(False)
    ysep = (ys["TS1NN"] + ys["EEGNet"]) / 2
    for ax in (ax_a, ax_b):
        ax.axhline(ysep, color=C["grid"], lw=0.8, zorder=0)
    for y0, y1, txt in ((ys["MDM"] + 2.4, ys["TS1NN"] - 2.4, "classical"),
                        (ys["EEGNet"] + 2.4, ys["Shallow"] - 2.4, "networks")):
        fig.add_artist(plt.Line2D([3.6 / W, 3.6 / W], [y1 / H, y0 / H], color=C["ink_secondary"], lw=0.6,
                                  transform=fig.transFigure))
        st.text_mm(fig, 2.6, (y0 + y1) / 2, txt, rotation=90, ha="right", va="center", color=C["ink_secondary"],
                   style="italic")

    rows, drawn = [], []
    # ------------------------------------------------------------------ panel a (unchanged from R23E)
    off = {"LD": 1.55, "IRL": 0.0, "PERMF": -1.55}
    for code, lab in AUD:
        col, mk = C[lab], M[lab]
        for f, d, name in DEC:
            key = f"{f}|N2000|{d}|{code}|k10"
            rec = e1[f"detection_table_{f}"][key]
            b = bud[(f, "N2000", d, code, "10")]
            if not (rec["rate"] == float(b["rate"]) and rec["cp95"][0] == float(b["cp_lo"])
                    and rec["cp95"][1] == float(b["cp_hi"]) and rec["n"] == int(b["n"]) == N):
                raise SystemExit(f"JSON and budget TSV disagree for {key}")
            yy = ys[d] + off[code]
            seg, = ax_a.plot([rec["cp95"][0], rec["cp95"][1]], [yy, yy], color=col, lw=LW["interval"])
            pt, = ax_a.plot([rec["rate"]], [yy], marker=mk, ms=MK["size"], mfc=col, mec=col, mew=MK["edge"] + 0.3,
                            ls="none", zorder=3)
            drawn.append((seg, pt))
            rows.append({"figure": NAME, "panel": "a", "element": f"a|{code}|{d}", "series": lab, "row_label": name,
                         "quantity": "share of n = 83 participants flagged (proportion); G2000 guard status in the key",
                         "marker": mk, "filled": "full", "transform": "none", "semantic": f"audit:{lab}",
                         "source": SRC_E1, "source_sha256": st.sha256(SRC_E1),
                         "key_path": f"/detection_table_{f}/{key}/{{rate,cp95}}",
                         "source_point": rec["rate"], "source_lo": rec["cp95"][0], "source_hi": rec["cp95"][1]})
    ax_a.set_xlim(-0.02, 1.0)
    ax_a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax_a.set_xlabel("share flagged\nClopper–Pearson 95% CI", labelpad=2, linespacing=1.15)
    top_ax = ax_a.secondary_xaxis("top", functions=(lambda s: s * N, lambda c_: c_ / N))
    top_ax.set_xticks([0, 20, 40, 60, 83])
    top_ax.tick_params(length=2.0, pad=1.2, labelcolor=C["ink_secondary"], color=C["ink_secondary"])
    top_ax.spines["top"].set_color(C["ink_secondary"])
    top_ax.set_xlabel("participants flagged", labelpad=2.0, color=C["ink_secondary"], fontsize=FS["tick"])

    # ------------------------------------------------------------------ panel b (three pairings)
    for xv in (-0.10, 0.10):
        ax_b.axvline(xv, color=C["ink_secondary"], lw=LW["margin_line"], ls=(0, (2.2, 1.6)), zorder=1)
    ax_b.axvline(0, color=C["ink"], lw=LW["zero_line"], zorder=1)
    poff = {"E1-P": 1.55, "RA-1": 0.0, "S8": -1.55}
    n_state = {}
    for fam, arm_a, arm_b, m, mk, _, frozen_suffix in PAIRINGS:
        for f, d, name in DEC:
            sel = [r for r in ra1 if r["family"].startswith(fam) and r["decoder"] == d and r["arm_A"] == arm_a
                   and r["arm_B"] == arm_b and r["route"] == "N2000" and r["k"] == "10"]
            if len(sel) != 1:
                raise SystemExit(f"{fam} {d}: {len(sel)} rows")
            r = sel[0]
            diff = float(r["diff_B_minus_A"])
            lo, hi = float(r["m10_lo_B_minus_A"]), float(r["m10_hi_B_minus_A"])
            holm, cls = float(r["holm_p"]), r["classification_m10"]
            if int(r["holm_m"]) != m or int(r["n"]) != N or int(r["k"]) != 10:
                raise SystemExit(f"{fam} {d}: family size/n/k mismatch")
            if frozen_suffix:
                fr = frozen[(fam, f"{f}|N2000|{d}|{frozen_suffix}")]
                if (-float(fr["diff_A_minus_B"]), -float(fr["newcombe_method10_v1_hi"]),
                        -float(fr["newcombe_method10_v1_lo"]), float(fr["holm_p"])) != (diff, lo, hi, holm):
                    if max(abs(a - b) for a, b in zip((-float(fr["diff_A_minus_B"]), -float(fr["newcombe_method10_v1_hi"]),
                                                       -float(fr["newcombe_method10_v1_lo"]), float(fr["holm_p"])),
                                                      (diff, lo, hi, holm))) > 1e-12:
                        raise SystemExit(f"{fam} {d}: differs from the frozen family table")
            filled = holm < 0.05
            fill = "full" if filled else ("bottom" if (lo > 0 or hi < 0) else "none")
            if filled != (cls == "B detects more participants"):
                raise SystemExit(f"{fam} {d}: Holm and classification disagree ({cls})")
            if not filled and cls != "unresolved at this budget":
                raise SystemExit(f"{fam} {d}: unexpected classification {cls}")
            n_state[(fam, fill)] = n_state.get((fam, fill), 0) + 1
            yy = ys[d] + poff[fam]
            seg, = ax_b.plot([lo, hi], [yy, yy], color=PAIR, lw=LW["interval"], zorder=2)
            ms = MK["size"] + (0.6 if mk == "o" else 0.2 if mk == "s" else 0.0)
            pt, = ax_b.plot([diff], [yy], marker=mk, ms=ms, mec=PAIR, mew=MK["edge"] + 0.2,
                            mfc=PAIR if fill != "none" else "white", fillstyle=fill, markerfacecoloralt="white",
                            ls="none", zorder=3)
            drawn.append((seg, pt))
            rows.append({"figure": NAME, "panel": "b", "element": f"{fam}|{d}", "series": f"IRL - LD ({fam})",
                         "row_label": name,
                         "quantity": "paired difference in proportion flagged, IRL - LD; Newcombe method 10 v1.0.0 95%",
                         "marker": mk, "filled": fill, "semantic": "contrast_family:IRL-LD",
                         "transform": "IRL - LD = diff_B_minus_A; [m10_lo_B_minus_A, m10_hi_B_minus_A]",
                         "source": SRC_RA1, "source_sha256": st.sha256(SRC_RA1),
                         "key_path": f"{r['family']}|{d} (holm_p={holm!r}; classification={cls})",
                         "source_point": diff, "source_lo": lo, "source_hi": hi})
    expect = {("E1-P", "full"): 6, ("E1-P", "bottom"): 1, ("RA-1", "full"): 3, ("RA-1", "bottom"): 1,
              ("RA-1", "none"): 3, ("S8", "full"): 2, ("S8", "none"): 5}
    if n_state != expect:
        raise SystemExit(f"fill states {n_state}")
    ax_b.set_xlim(-0.24, 0.66)
    ax_b.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax_b.set_xticklabels(["−0.2", "0", "0.2", "0.4", "0.6"])
    ax_b.set_xlabel("IRL − LD, share flagged\nNewcombe method 10, 95% CI", labelpad=2, linespacing=1.15)
    ax_b.text(0.0, top + 0.6, "±0.10", ha="center", va="bottom", fontsize=FS["annotation"], color=C["ink_secondary"])
    ax_b.annotate("", xy=(0.62, top + 6.0), xytext=(0.36, top + 6.0),
                  arrowprops=dict(arrowstyle="-|>", lw=0.6, color=C["ink_secondary"], mutation_scale=6),
                  annotation_clip=False)
    ax_b.text(0.36, top + 6.0, "IRL more ", ha="right", va="center", fontsize=FS["annotation"],
              color=C["ink_secondary"])

    ttl = H - 1.2
    st.panel_letter(fig, 1.0, ttl + 0.4, "a")
    st.text_mm(fig, 5.6, ttl, "Shares flagged", fontsize=FS["panel_title"], va="top", fontweight="bold")
    st.text_mm(fig, 5.6, ttl - 4.1, "N2000, $k$ = 10, $n$ = 83", va="top", color=C["ink_secondary"])
    st.panel_letter(fig, xb0 - 4.6, ttl + 0.4, "b")
    st.text_mm(fig, xb0, ttl, "IRL − LD under three pairings", fontsize=FS["panel_title"], va="top",
               fontweight="bold")

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    kx, ky = 5.6, ttl - 8.9
    for code, lab in AUD:
        fig.add_artist(plt.Line2D([(kx + 0.2) / W, (kx + 3.8) / W], [ky / H, ky / H], color=C[lab],
                                  lw=LW["interval"], transform=fig.transFigure))
        km = plt.Line2D([(kx + 2.0) / W], [ky / H], marker=M[lab], ms=MK["size"], mec=C[lab],
                        mfc=C[lab], mew=MK["edge"] + 0.3, ls="none", transform=fig.transFigure)
        fig.add_artist(km)
        st.legend_entry(NAME, f"audit:{lab}", lab + (" (guard failed)" if guard[code] else ""), km, line=C[lab])
        t = st.text_mm(fig, kx + 4.8, ky, lab + (" (guard failed)" if guard[code] else ""), va="center")
        kx = t.get_window_extent(rend).x1 / fig.dpi / st.MM + 2.6
    # key of panel b: pairing (shape), one line each; decision (fill) on one line
    for i, (fam, _, _, _, mk, txt, _) in enumerate(PAIRINGS):
        ky = ttl - 5.4 - 3.9 * i
        ms = MK["size"] + (0.6 if mk == "o" else 0.2 if mk == "s" else 0.0)
        km = plt.Line2D([(xb0 + 1.4) / W], [ky / H], marker=mk, ms=ms, mfc=PAIR, mec=PAIR,
                        mew=MK["edge"] + 0.2, ls="none", transform=fig.transFigure)
        fig.add_artist(km)
        st.legend_entry(NAME, "contrast_family:IRL-LD", f"{txt} [{fam}]", km)
        st.text_mm(fig, xb0 + 3.4, ky, txt, va="center")
    kx, ky = xb0, ttl - 5.4 - 3.9 * 3
    for fill, txt in (("full", "Holm $p$ < 0.05"), ("bottom", "unadjusted only"), ("none", "includes 0")):
        km = plt.Line2D([(kx + 1.4) / W], [ky / H], marker="o", ms=MK["size"] + 0.6,
                        mfc=PAIR if fill != "none" else "white", fillstyle=fill,
                        markerfacecoloralt="white", mec=PAIR, mew=MK["edge"] + 0.2, ls="none",
                        transform=fig.transFigure)
        fig.add_artist(km)
        st.legend_entry(NAME, "contrast_family:IRL-LD", txt + f" [{fill}]", km)
        t = st.text_mm(fig, kx + 3.4, ky, txt, va="center")
        kx = t.get_window_extent(rend).x1 / fig.dpi / st.MM + 2.0

    for row, (seg, pt) in zip(rows, drawn):
        px, x0, x1, py = st.seg_point(seg, pt)
        white = st.matplotlib.colors.to_hex(pt.get_markerfacecolor()) == "#ffffff"
        filled = "none" if white else pt.get_fillstyle()
        ok = (px == row["source_point"] and x0 == row["source_lo"] and x1 == row["source_hi"]
              and filled == row["filled"])
        row.update({"x_point": px, "x_lo": x0, "x_hi": x1, "y": py, "readback_equal": ok, **st.colours_of(pt, seg)})
        if not ok:
            raise SystemExit(f"readback mismatch {row['element']}")
    counts = {p: sum(r["panel"] == p for r in rows) for p in "ab"}
    if counts != {"a": 21, "b": 21}:
        raise SystemExit(f"element counts {counts}")
    st.register_panels(NAME, {"a": (0, 0, xb0 - 6.0, H + 0.1), "b": (xb0 - 6.0, 0, W + 0.1, H + 0.1)})
    rec = st.qa_record(fig, NAME)
    st.save(fig, NAME)
    st.write_plotted(NAME, rows)
    print(f"{NAME}: {counts}, readback exact; fill states {n_state}; {rec['width_mm']} x {rec['height_mm']} mm; "
          f"font {rec['min_fontsize_pt']}-{rec['max_fontsize_pt']} pt; {rec['n_text']} text objects")


if __name__ == "__main__":
    main()
