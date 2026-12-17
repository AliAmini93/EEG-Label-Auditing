"""R23E: unchanged copy of R23D/scripts/r23d_fig_budget.py except the style import (r23e_style) and the environment
switch names (R23E_*). Figure content and geometry are unchanged unless stated in R23E/FIGURE_PROVENANCE.md.
"""
#!/usr/bin/env python3
"""R23C++ copy of R23C_PLUS/scripts/r23cp_fig_budget.py (path-adapted; drawing code unchanged).

Figure kept UNCHANGED in R23C++ (already carries the audit palette; MISSION_C_COLOR K1). This copy imports
r23d_style (R23C_COLOR/figure_style.json, whose audit and neutral colours equal R23C+), renders with the R23C+
metadata, writes its ledgers to R23C_COLOR/figures and adds the drawn colours to each ledger row. The build asserts
that the PDF/SVG/PNG bytes equal the R23C+ files (check C.unchanged.bytes). R23C+ docstring follows.

R23C+ CP2: supplementary refit-budget figure (supplement \\label{fig:budget}; file figures/figS_refit_budget).

Visual-first redraw of R23C (R23C_PLUS/before/figS_refit_budget.*). Data unchanged: R23B/tables/T_detection_budget_
unrounded.tsv rows with path = N2000, audits LD, IRL and PERMF, every observed k (classical 2, 4, 10, 20; networks 2, 4,
10), share of n = 83 flagged with Clopper-Pearson 95% intervals, cross-checked against
reports/r21/aggregate/R21C_E1_results.json /detection_table_{classical,network}. Lines join observed budgets only; network
k = 20 was never run and is drawn as a hatched "not run" band with no value (no interpolation or extrapolation).
NEW in R23C+: guard status on the G2000 reference from R23B/tables/T_guard_cells.tsv (family, G2000, decoder, audit, k):
open marker = guard failed (PERM-F at every k; IRL MDM at k = 2), filled = guard passed. Figure title and explanatory
text block moved to the caption.

Run from the repository root:
  "<fixed interpreter>" -I -B \
      publication/label_auditing_r23_20261209/R23C_COLOR/scripts/r23d_fig_budget.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r23e_style as st  # noqa: E402

st.setup()
plt = st.plt
C, M, FS, LW, MK = st.C, st.M, st.FS, st.LW, st.MK

SRC_BUD = st.REL + "R23B/tables/T_detection_budget_unrounded.tsv"
SRC_E1 = "reports/r21/aggregate/R21C_E1_results.json"
SRC_GRD = st.REL + "R23B/tables/T_guard_cells.tsv"
NAME = "figS_refit_budget"
DEC = [("classical", "MDM", "MDM"), ("classical", "CSPLDA", "CSP+LDA"), ("classical", "TSLR", "TS+LR"),
       ("classical", "TSSVM", "TS+SVM"), ("classical", "TS1NN", "TS+1NN"), ("network", "EEGNet", "EEGNet"),
       ("network", "Shallow", "ShallowConvNet")]
AUD = [("LD", "LD", -0.045), ("IRL", "IRL", 0.0), ("PERMF", "PERM-F", 0.045)]
KS = [2, 4, 10, 20]
LS = {"LD": "-", "IRL": (0, (4.0, 1.6)), "PERM-F": (0, (1.0, 1.4))}
EXPECTED_GUARD_FAILED = {("classical", "MDM", "IRL", 2)} | {(f, d, "PERMF", k) for f, d, _ in DEC for k in KS
                                                           if not (f == "network" and k == 20)}


def main():
    bud = [r for r in st.tsv(SRC_BUD) if r["path"] == "N2000"]
    e1 = st.jload(SRC_E1)
    grd = {(r["family"], r["reference"], r["decoder"], r["audit"], r["k"]): r for r in st.tsv(SRC_GRD)}
    idx = {(r["family"], r["decoder"], r["audit"], int(r["k"])): r for r in bud}

    W, H = 160.0, 88.0
    fig = st.figure(W, H)
    pw, ph = 29.0, 27.0
    x0s = [16.0, 53.0, 90.0, 127.0]
    y0s = [H - 6.5 - ph, H - 6.5 - ph - 15.5 - ph]
    rows, drawn, missing, failed, callouts = [], [], [], set(), []
    for i, (fam, dec, name) in enumerate(DEC):
        ax = st.axes_mm(fig, x0s[i % 4], y0s[i // 4], pw, ph)
        st.clean(ax, grid_axis="y")
        ax.set_xscale("log")
        ax.set_xlim(1.6, 25)
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) for k in KS])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.04)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"] if i % 4 == 0 else [])
        ax.text(0.0, 1.04, name, transform=ax.transAxes, fontsize=FS["panel_title"], fontweight="bold",
                va="bottom", ha="left")
        ax.axvline(10, color=C["ink_secondary"], lw=0.5, ls=(0, (1.0, 1.6)), zorder=0.8)
        if i == 0:
            ax.annotate("Fig. 2", xy=(10, 1.0), xytext=(0, 1.6), textcoords="offset points", ha="center",
                        va="bottom", fontsize=FS["annotation"], color=C["ink_secondary"],
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))   # box clear of the y = 1 grid
        if fam == "network":
            ax.axvspan(14.5, 25, fc="white", ec=C["hatch"], hatch="////", lw=0, alpha=0.35, zorder=0)
            ax.text(19.0, 0.55, "not run", rotation=90, ha="center", va="center", fontsize=FS["annotation"],
                    color=C["ink"], style="italic",
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        for code, lab, dx in AUD:
            xs, ys_ = [], []
            for k in KS:
                r = idx.get((fam, dec, code, k))
                if r is None:
                    if not (fam == "network" and k == 20):
                        raise SystemExit(f"unexpected missing budget cell {fam} {dec} {code} k={k}")
                    missing.append(f"{fam}|N2000|{dec}|{code}|k20")
                    continue
                j = e1[f"detection_table_{fam}"].get(f"{fam}|N2000|{dec}|{code}|k{k}")
                if j is not None and (j["rate"], j["cp95"][0], j["cp95"][1]) != (
                        float(r["rate"]), float(r["cp_lo"]), float(r["cp_hi"])):
                    raise SystemExit(f"TSV/JSON mismatch {dec} {code} k={k}")
                if int(r["n"]) != 83:
                    raise SystemExit("n != 83")
                g = grd[(fam, "G2000", dec, code, str(k))]
                gf = g["guard_failed"] == "True"
                if gf:
                    failed.add((fam, dec, code, k))
                xk = k * math.exp(dx)
                seg, = ax.plot([xk, xk], [float(r["cp_lo"]), float(r["cp_hi"])], color=C[lab], lw=0.8, zorder=2)
                pt, = ax.plot([xk], [float(r["rate"])], marker=M[lab], ms=MK["size"] - 1.0, mec=C[lab],
                              mfc=C[lab], mew=0.9, ls="none", zorder=3)
                if gf and code != "PERMF":       # the only non-PERM-F guard failure: ring + call-out
                    ax.plot([xk], [float(r["rate"])], marker="o", ms=MK["size"] + 3.6, mfc="none", mec=C["ink"],
                            mew=0.7, ls="none", zorder=3.5)
                    ax.annotate("IRL guard\nfailed", xy=(xk, float(r["rate"])), xytext=(1.75, 0.84), ha="left",
                                va="center", fontsize=FS["annotation"], color=C["ink"], linespacing=1.0,
                                arrowprops=dict(arrowstyle="-", lw=0.5, color=C["ink_secondary"], shrinkA=0.5,
                                                shrinkB=3.2))
                    callouts.append((fam, dec, code, k))
                drawn.append((seg, pt))
                xs.append(xk)
                ys_.append(float(r["rate"]))
                rows.append({"figure": NAME, "panel": name, "element": f"{fam}|N2000|{dec}|{code}|k{k}",
                             "series": lab, "row_label": f"{name} k = {k}",
                             "quantity": "share of n = 83 flagged on N2000 (y); CP 95% interval (vertical); "
                                         f"G2000 guard {'failed' if gf else 'passed'} (PERM-F: key label; "
                                         "IRL MDM k = 2: ring and call-out)",
                             "marker": M[lab], "filled": True,
                             "transform": f"x drawn at k*exp({dx}) (dodge); y untransformed",
                             "source": SRC_BUD, "source_sha256": st.sha256(SRC_BUD),
                             "key_path": f"family={fam}, path=N2000, decoder={dec}, audit={code}, k={k} (rate, cp_lo, "
                                         f"cp_hi); guard: {SRC_GRD} ({fam}, G2000, {dec}, {code}, {k}) guard_failed",
                             "source_point": float(r["rate"]), "source_lo": float(r["cp_lo"]),
                             "source_hi": float(r["cp_hi"])})
            ax.plot(xs, ys_, color=C[lab], lw=1.0, ls=LS[lab], zorder=1)
        if i // 4 == 1 or i == 3:
            ax.set_xlabel("refits $k$", labelpad=1.5)
    if failed != EXPECTED_GUARD_FAILED:
        raise SystemExit(f"guard-failed set differs: {sorted(failed ^ EXPECTED_GUARD_FAILED)}")
    if callouts != [("classical", "MDM", "IRL", 2)]:
        raise SystemExit(f"call-outs {callouts}")
    st.text_mm(fig, 2.0, (y0s[0] + y0s[1] + ph) / 2, "share flagged, CP 95% CI", rotation=90, va="center",
               ha="left", fontsize=FS["axis_label"])
    # key in the eighth cell
    lx, ly = x0s[3] + 1.0, y0s[1] + ph - 1.0
    for i, (code, lab, _) in enumerate(AUD):
        yy = ly - i * 4.4
        fig.add_artist(plt.Line2D([lx / W, (lx + 5.0) / W], [yy / H, yy / H], color=C[lab], lw=1.0, ls=LS[lab],
                                  transform=fig.transFigure))
        fig.add_artist(plt.Line2D([(lx + 2.5) / W], [yy / H], marker=M[lab], ms=MK["size"] - 1.0, mec=C[lab],
                                  mfc=C[lab], mew=0.9, ls="none", transform=fig.transFigure))
        st.text_mm(fig, lx + 6.6, yy, {"LD": "LD", "IRL": "IRL", "PERM-F": "PERM-F\n(guard failed)"}[lab],
                   va="center", linespacing=1.0)
    for row, (seg, pt) in zip(rows, drawn):
        (xa, xb), (y0, y1) = seg.get_xdata(), seg.get_ydata()
        px, py = pt.get_xdata()[0], pt.get_ydata()[0]
        hollow = st.matplotlib.colors.to_hex(pt.get_markerfacecolor()) == "#ffffff"
        ok = (py == row["source_point"] and y0 == row["source_lo"] and y1 == row["source_hi"] and xa == xb == px
              and hollow != row["filled"])
        row.update({"x_point": float(py), "x_lo": float(y0), "x_hi": float(y1), "y": float(px), "readback_equal": ok})
        row.update({"semantic": "audit:" + row["series"], **st.colours_of(pt, seg)})
        if not ok:
            raise SystemExit(f"readback mismatch {row['element']}")
    if len(rows) != 5 * 3 * 4 + 2 * 3 * 3 or len(missing) != 6:
        raise SystemExit(f"element count {len(rows)} missing {len(missing)}")
    st.register_panels(NAME, {"panels": (0, 0, x0s[3] - 2.0, H + 0.1), "key": (x0s[3] - 2.0, 0, W + 0.1, H + 0.1)})
    rec = st.qa_record(fig, NAME)
    st.save(fig, NAME)
    st.write_plotted(NAME, rows)
    print(f"{NAME}: {len(rows)} points with CP bars; network k = 20 not run ({len(missing)} cells, hatched, no "
          f"value); guard failed {len(failed)} points; readback exact; {rec['width_mm']} x {rec['height_mm']} mm; "
          f"font {rec['min_fontsize_pt']}-{rec['max_fontsize_pt']} pt; {rec['n_text']} text objects")


if __name__ == "__main__":
    main()
