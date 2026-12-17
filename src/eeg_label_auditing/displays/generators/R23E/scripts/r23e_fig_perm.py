"""R23E: unchanged copy of R23D/scripts/r23d_fig_perm.py except the style import (r23e_style) and the environment
switch names (R23E_*). Figure content and geometry are unchanged unless stated in R23E/FIGURE_PROVENANCE.md.
"""
#!/usr/bin/env python3
"""R23C++ copy of R23C_PLUS/scripts/r23cp_fig_perm.py (path-adapted; drawing code unchanged).

Figure kept UNCHANGED in R23C++ (already carries the audit palette; MISSION_C_COLOR K1). This copy imports
r23d_style (R23C_COLOR/figure_style.json, whose audit and neutral colours equal R23C+), renders with the R23C+
metadata, writes its ledgers to R23C_COLOR/figures and adds the drawn colours to each ledger row. The build asserts
that the PDF/SVG/PNG bytes equal the R23C+ files (check C.unchanged.bytes). R23C+ docstring follows.

R23C+ CP2: permutation-null figure (manuscript \\label{fig:perm}; file figures/fig_permutation_nulls).

Visual-first redraw of the R23C figure (R23C_PLUS/before/fig_permutation_nulls.*). Data unchanged: all 18 rows of
R23B/tables/T_S3_permutation_nulls_unrounded.tsv (cohort mean of the per-refit null statistic, 95% t interval over
n = 83 Dreyer2023 participants), cross-checked exactly against reports/r21/aggregate/R21C_E1_results.json
/S3_permutation_nulls/<cell>/{PERMF_null_mean,PERMRF_null_mean}.
  a  classical decoders on the trial-grouped references G500, G2000, Sin: PERM-F (folds fixed) and PERM-RF (folds
     recomputed); TS+MLP at k = 4 (runs_used), others k = 10.
  b  networks on G500 and G2000 and, in a separate shaded block, the own-unit-invariant comparator S-empty.
     PERM-RF was not run for networks: a dashed hollow placeholder in the status column marks each such cell; nothing
     is drawn at a value.
Over-rejection marks (dagger) come from R23B/tables/T_guard_cells.tsv (PERMRF at the row's k, failed_cp). PERM-F's guard
fails in every cell by the mean criterion (asserted). Values x 100 to pp once; readback compares exactly.

Run from the repository root:
  "<fixed interpreter>" -I -B \
      publication/label_auditing_r23_20261209/R23C_COLOR/scripts/r23d_fig_perm.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r23e_style as st  # noqa: E402

st.setup()
plt = st.plt
C, M, FS, LW, MK = st.C, st.M, st.FS, st.LW, st.MK

SRC_TSV = st.REL + "R23B/tables/T_S3_permutation_nulls_unrounded.tsv"
SRC_E1 = "reports/r21/aggregate/R21C_E1_results.json"
SRC_GRD = st.REL + "R23B/tables/T_guard_cells.tsv"
NAME = "fig_permutation_nulls"
DN = {"MDM": "MDM", "CSPLDA": "CSP+LDA", "TSLR": "TS+LR", "TSSVM": "TS+SVM", "TS1NN": "TS+1NN", "TSMLP": "TS+MLP",
      "EEGNet": "EEGNet", "Shallow": "ShallowConvNet"}
REFLAB = {"G500": "G500", "G2000": "G2000", "Sin": "Sin", "S0": "S∅"}
EMPTY = ("", "nan", "NaN")


def main():
    tsv = st.tsv(SRC_TSV)
    s3 = st.jload(SRC_E1)["S3_permutation_nulls"]
    grd = {(r["family"], r["reference"], r["decoder"], r["audit"], r["k"]): r for r in st.tsv(SRC_GRD)}
    if len(tsv) != 18 or [r["cell"] for r in tsv] != list(s3):
        raise SystemExit("T_S3 rows do not match the 18 S3 cells in order")
    for r in tsv:
        j = s3[r["cell"]]
        if (float(r["permf_mean"]), float(r["permf_lo"]), float(r["permf_hi"])) != (
                j["PERMF_null_mean"]["mean"], j["PERMF_null_mean"]["lo"], j["PERMF_null_mean"]["hi"]):
            raise SystemExit(f"PERM-F TSV/JSON mismatch {r['cell']}")
        if "PERMRF_null_mean" in j:
            if (float(r["permrf_mean"]), float(r["permrf_lo"]), float(r["permrf_hi"])) != (
                    j["PERMRF_null_mean"]["mean"], j["PERMRF_null_mean"]["lo"], j["PERMRF_null_mean"]["hi"]):
                raise SystemExit(f"PERM-RF TSV/JSON mismatch {r['cell']}")
        elif r["permrf_mean"] not in EMPTY:
            raise SystemExit(f"TSV has PERM-RF where JSON has none: {r['cell']}")
        if int(r["n"]) != 83:
            raise SystemExit("n != 83")

    cls_rows = [r for r in tsv if r["cell"].startswith("classical")]
    net_rows = [r for r in tsv if r["cell"].startswith("network") and "|S0|" not in r["cell"]]
    s0_rows = [r for r in tsv if "|S0|" in r["cell"]]

    def by_ref(rows, ref):
        return [r for r in rows if r["cell"].split("|")[1] == ref]

    def kk_of(r):
        k = r["runs_used"]
        return "10" if k in EMPTY else str(int(float(k)))

    # ------------------------------------------------------------------ layout: a above b, same two x scales
    W = 160.0
    rha, rhb, gap, s0_gap = 4.3, 3.5, 2.4, 3.4
    head, mid, foot = 14.0, 15.0, 12.0
    ha_ = 12 * rha + 2 * gap
    hb_ = 6 * rhb + gap + s0_gap
    H = round(head + ha_ + mid + hb_ + foot, 1)
    fig = st.figure(W, H)
    top_a = H - head
    bot_a = top_a - ha_
    top_b = bot_a - mid
    bot_b = top_b - hb_

    def layout(blocks_in, gaps, top, rh):
        ys, y, blocks = {}, top - rh / 2, []
        for bi, block in enumerate(blocks_in):
            if bi:
                y -= gaps[bi - 1]
            y0 = y
            for r in block:
                ys[r["cell"]] = y
                y -= rh
            blocks.append((y0, y + rh, block))
        return ys, blocks

    ys_a, blocks_a = layout([by_ref(cls_rows, "G500"), by_ref(cls_rows, "G2000"), by_ref(cls_rows, "Sin")],
                            [gap, gap], top_a, rha)
    ys_b, blocks_b = layout([by_ref(net_rows, "G500"), by_ref(net_rows, "G2000"), s0_rows], [gap, s0_gap], top_b,
                            rhb)
    xn0, wn = 37.0, 64.0             # null mean (pp)
    xf0, wf = 109.0, 42.0            # false-rejection share on the reference (guard)
    XN = (-7.6, 1.4)
    fr_hi = max(float(grd[(r["cell"].split("|")[0], r["cell"].split("|")[1], r["cell"].split("|")[2], a, kk_of(r))]
                      ["cp_hi"]) for r in tsv for a in ("PERMF", "PERMRF")
                if (r["cell"].split("|")[0], r["cell"].split("|")[1], r["cell"].split("|")[2], a, kk_of(r)) in grd)
    XF = (-0.006, round(fr_hi + 0.012, 2))
    axes = {}
    for pan, yb, yt, ys, rh in (("a", bot_a, top_a, ys_a, rha), ("b", bot_b, top_b, ys_b, rhb)):
        an = st.axes_mm(fig, xn0, yb, wn, yt - yb)
        af = st.axes_mm(fig, xf0, yb, wf, yt - yb)
        for ax in (an, af):
            ax.set_ylim(yb, yt)
            st.clean(ax, grid_axis="x")
            ax.tick_params(axis="y", length=0)
        an.set_xlim(*XN)
        an.axvline(0, color=C["ink"], lw=LW["zero_line"], zorder=1)
        an.set_xticks([-7, -6, -5, -4, -3, -2, -1, 0, 1])
        an.set_xticklabels(["−7", "", "−5", "", "−3", "", "−1", "0", "1"])
        af.set_xlim(*XF)
        af.axvline(0.05, color=C["ink"], lw=LW["margin_line"], ls=(0, (2.2, 1.6)), zorder=1)
        af.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
        af.set_xticklabels(["0", "0.05", "0.1", "0.15", "0.2"])
        af.set_yticks([])
        af.spines["left"].set_visible(False)
        cells = sorted(ys, key=lambda c: -ys[c])
        an.set_yticks([ys[c] for c in cells])
        an.set_yticklabels([DN[c.split("|")[2]] + (" ($k$ = 4)" if kk_of(next(r for r in tsv if r["cell"] == c)) == "4"
                                                   else "") for c in cells])
        axes[pan] = (an, af)
    axes["b"][0].set_xlabel("null mean (pp), 95% $t$ CI", labelpad=2)
    axes["b"][1].set_xlabel("false-rejection share, CP 95% CI", labelpad=2)
    # reference-group brackets and labels
    for blocks, rh in ((blocks_a, rha), (blocks_b, rhb)):
        for (y0, y1, block) in blocks:
            ref = block[0]["cell"].split("|")[1]
            yt, yb = y0 + rh / 2 - 0.4, y1 - rh / 2 + 0.4
            fig.add_artist(plt.Line2D([10.0 / W] * 2, [yb / H, yt / H], color=C["ink_secondary"], lw=0.6,
                                      transform=fig.transFigure))
            st.text_mm(fig, 9.0, (yt + yb) / 2, REFLAB[ref], ha="right", va="center",
                       fontweight="bold" if ref == "S0" else "normal")
    # S-empty: dashed box (as in Figure 1), not a reference
    # the box's lower edge lies on the panel-b x-axis line (just below it read as a doubled axis)
    s0y0, s0y1 = blocks_b[2][0] + rhb / 2 + 0.5, bot_b
    fig.add_artist(st.matplotlib.patches.FancyBboxPatch(
        (0.6 / W, s0y1 / H), (xf0 + wf + 1.0 - 0.6) / W, (s0y0 - s0y1) / H, boxstyle="round,pad=0,rounding_size=0.006",
        fc="none", ec=C["ink_secondary"], lw=0.6, ls=(0, (2.0, 1.4)), transform=fig.transFigure))
    axes["b"][0].text(XN[0] + 0.2, (s0y0 + s0y1) / 2, "comparator", ha="left", va="center", style="italic",
                      fontsize=FS["annotation"], color=C["ink"])

    rows, drawn, over, notrun = [], [], [], []
    for pan, ys, block_rows, rh in (("a", ys_a, cls_rows, rha), ("b", ys_b, net_rows + s0_rows, rhb)):
        an, af = axes[pan]
        for r in block_rows:
            fam, ref, dec = r["cell"].split("|")
            kk = kk_of(r)
            g = grd[(fam, ref, dec, "PERMF", kk)]
            if g["guard_failed"] != "True" or g["failed_mean"] != "True":
                raise SystemExit(f"PERM-F guard not failed by the mean criterion: {r['cell']}")
            y = ys[r["cell"]]
            dy = 0.95 if pan == "a" else 0.0
            series = [("PERM-F", "permf", "PERMF", y + dy)]
            if r["permrf_mean"] not in EMPTY:
                if pan != "a":
                    raise SystemExit("network PERM-RF value present")
                series.append(("PERM-RF", "permrf", "PERMRF", y - dy))
            elif fam != "network":
                raise SystemExit(f"classical row without PERM-RF: {r['cell']}")
            else:
                notrun.append(r["cell"])
            for lab, pre, code, yy in series:
                ms = MK["size"] - (0.6 if lab == "PERM-RF" else 0)
                m, lo, hi = (100 * float(r[f"{pre}_mean"]), 100 * float(r[f"{pre}_lo"]), 100 * float(r[f"{pre}_hi"]))
                seg, = an.plot([lo, hi], [yy, yy], color=C[lab], lw=LW["interval"], zorder=2)
                pt, = an.plot([m], [yy], marker=M[lab], ms=ms, color=C[lab], mec=C[lab], ls="none", zorder=3)
                drawn.append((seg, pt))
                rows.append({"figure": NAME, "panel": pan, "element": f"{r['cell']}|{lab}", "series": lab,
                             "row_label": f"{REFLAB[ref]} {DN[dec]} (k = {kk})",
                             "quantity": "cohort mean of the per-refit null statistic, pp; 95% t interval",
                             "marker": M[lab], "filled": True, "transform": "x 100 (proportion to pp)",
                             "source": SRC_TSV, "source_sha256": st.sha256(SRC_TSV),
                             "key_path": f"{r['cell']} ({pre}_mean, {pre}_lo, {pre}_hi); = {SRC_E1} "
                                         f"/S3_permutation_nulls/{r['cell']}/{code}_null_mean",
                             "source_point": m, "source_lo": lo, "source_hi": hi})
                gr = grd[(fam, ref, dec, code, kk)]
                if int(gr["n"]) != 83:
                    raise SystemExit("guard n != 83")
                fr = int(gr["false_rejections"]) / int(gr["n"])
                flo, fhi = float(gr["cp_lo"]), float(gr["cp_hi"])
                seg, = af.plot([flo, fhi], [yy, yy], color=C[lab], lw=LW["interval"], zorder=2)
                pt, = af.plot([fr], [yy], marker=M[lab], ms=ms, color=C[lab], mec=C[lab], ls="none", zorder=3)
                drawn.append((seg, pt))
                note = ""
                if gr["failed_cp"] == "True":
                    if lab != "PERM-RF" or flo <= 0.05:
                        raise SystemExit(f"unexpected failed_cp {r['cell']} {lab}")
                    over.append(r["cell"])
                    af.text(fhi + 0.004, yy, "†", fontsize=FS["annotation"] + 1, va="center", ha="left",
                            color=C["ink"], fontweight="bold")
                    note = "; failed_cp=True (dagger)"
                elif flo > 0.05:
                    raise SystemExit(f"CP lower bound above 0.05 without failed_cp: {r['cell']} {lab}")
                rows.append({"figure": NAME, "panel": pan, "element": f"{r['cell']}|{lab}|FR", "series": lab,
                             "row_label": f"{REFLAB[ref]} {DN[dec]} (k = {kk})",
                             "quantity": "share of n = 83 participants falsely rejected on the trial-grouped "
                                         "reference or comparator (guard); Clopper-Pearson 95%",
                             "marker": M[lab], "filled": True,
                             "transform": "false_rejections / n; [cp_lo, cp_hi] as committed",
                             "source": SRC_GRD, "source_sha256": st.sha256(SRC_GRD),
                             "key_path": f"{fam}|{ref}|{dec}|{code}|k{kk} (false_rejections={gr['false_rejections']}, "
                                         f"n, cp_lo, cp_hi){note}",
                             "source_point": fr, "source_lo": flo, "source_hi": fhi})
    if sorted(over) != sorted(["classical|G500|MDM", "classical|G2000|MDM", "classical|G2000|TSLR"]):
        raise SystemExit(f"unexpected PERM-RF over-rejection set {over}")
    if len(notrun) != 6:
        raise SystemExit(f"not-run network cells {len(notrun)}")
    axes["a"][1].text(0.05, top_a + 0.5, "0.05", ha="center", va="bottom", fontsize=FS["annotation"],
                      color=C["ink"])

    # ------------------------------------------------------------------ titles and key
    ttl = H - 1.2
    st.panel_letter(fig, 1.0, ttl + 0.4, "a")
    st.text_mm(fig, 5.6, ttl, "Classical decoders", fontsize=FS["panel_title"], fontweight="bold", va="top")
    tb = top_b + 5.6
    st.panel_letter(fig, 1.0, tb + 0.4, "b")
    st.text_mm(fig, 5.6, tb, "Networks", fontsize=FS["panel_title"], fontweight="bold", va="top")
    nr = st.text_mm(fig, 24.0, tb - 0.3, "PERM-RF not run", va="top", color=C["ink_secondary"])
    nr.set_gid("notrun|networks")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    kx, ky = xn0, ttl - 2.0
    for lab, txt in (("PERM-F", "PERM-F, folds fixed (guard failed)"), ("PERM-RF", "PERM-RF, folds recomputed")):
        fig.add_artist(plt.Line2D([(kx + 0.2) / W, (kx + 3.8) / W], [ky / H, ky / H], color=C[lab], lw=LW["interval"],
                                  transform=fig.transFigure))
        fig.add_artist(plt.Line2D([(kx + 2.0) / W], [ky / H], marker=M[lab],
                                  ms=MK["size"] - (0.6 if lab == "PERM-RF" else 0), color=C[lab], ls="none",
                                  transform=fig.transFigure))
        t = st.text_mm(fig, kx + 4.8, ky, txt, va="center")
        kx = t.get_window_extent(rend).x1 / fig.dpi / st.MM + 3.0
    st.text_mm(fig, kx + 1.0, ky, "†", va="center", ha="center", fontweight="bold", fontsize=FS["annotation"] + 1)
    st.text_mm(fig, kx + 3.0, ky, "over-rejects", va="center")

    for row, (seg, pt) in zip(rows, drawn):
        px, x0, x1, py = st.seg_point(seg, pt)
        for v in (px, x0, x1):
            if not math.isfinite(v):
                raise SystemExit("non-finite plotted value")
        ok = (px == row["source_point"] and x0 == row["source_lo"] and x1 == row["source_hi"])
        row.update({"x_point": px, "x_lo": x0, "x_hi": x1, "y": py, "readback_equal": ok})
        row.update({"semantic": "audit:" + row["series"], **st.colours_of(pt, seg)})
        if not ok:
            raise SystemExit(f"readback mismatch {row['element']}")
    n_f = sum(r["series"] == "PERM-F" and not r["element"].endswith("|FR") for r in rows)
    n_rf = sum(r["series"] == "PERM-RF" and not r["element"].endswith("|FR") for r in rows)
    n_fr = sum(r["element"].endswith("|FR") for r in rows)
    if (n_f, n_rf, n_fr) != (18, 12, 30):
        raise SystemExit(f"element counts PERM-F {n_f}, PERM-RF {n_rf}, false-rejection {n_fr}")
    st.register_panels(NAME, {"key": (0, H - 4.5, W + 0.1, H + 0.1), "a": (0, bot_a - 7.0, W + 0.1, H - 4.5),
                              "b": (0, 0, W + 0.1, bot_a - 7.0)})
    rec = st.qa_record(fig, NAME)
    st.save(fig, NAME)
    st.write_plotted(NAME, rows)
    with open(os.path.join(st.DRAFT or os.path.join(st.RCP, "figures"), "NOTRUN_fig_permutation_nulls.tsv"), "w",
              encoding="utf-8") as fh:
        fh.write("cell\taudit\tstatus\tdrawn_as\n")
        for c in notrun:
            fh.write(f"{c}\tPERM-RF\tnot run (no source value)\tpanel b label 'PERM-RF not run'; no marker, no value\n")
    print(f"{NAME}: PERM-F {n_f}, PERM-RF {n_rf}, false-rejection {n_fr}, not run {len(notrun)}, over-rejects "
          f"{len(over)}; readback exact; {rec['width_mm']} x {rec['height_mm']} mm; font {rec['min_fontsize_pt']}-"
          f"{rec['max_fontsize_pt']} pt; {rec['n_text']} text objects")


if __name__ == "__main__":
    main()
