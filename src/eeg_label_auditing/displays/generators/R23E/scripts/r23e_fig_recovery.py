"""R23E: unchanged copy of R23D/scripts/r23d_fig_recovery.py except the style import (r23e_style) and the environment
switch names (R23E_*). Figure content and geometry are unchanged unless stated in R23E/FIGURE_PROVENANCE.md.
"""
#!/usr/bin/env python3
"""R23D (owner item C5, interval visibility): copy of R23C_COLOR/scripts/r23cc_fig_recovery.py. Data, sources, row
order, status rules, colours, axes and every x read-back are unchanged. Changed: in Figure 4b and Figure S2 each 95% t
interval is drawn in its own lane just outside its marker (E*: above the disc; MIX: below the diamond), on top of the
markers and the leaky tick, with butt ends at the exact source limits; the E* and MIX markers are smaller (geometry in
R23D/figure_style.json 'interval_lanes'). Interval visibility is measured in two dimensions against every marker drawn
above the interval (qa/interval_visibility.tsv). R23E_CI_GEOMETRY=baseline (scratch previews only) redraws the R23C++
geometry so that the before and after states are measured by the same code.

R23C++ K1: recovery figures with semantic colour (adapted from R23C_PLUS/scripts/r23cp_fig_recovery.py, which is
unchanged). Data, sources, row order, status rules and every readback are those of R23C+; only the encodings below and
the layout fixes of owner item V10 change.

  figures/fig_recovery          main \\label{fig:recovery}
    a  own-label effect tau-hat (x) against inflation (y) for all 24 cells of R23B/tables/T_recovery_cells_unrounded.tsv,
       symmetric-log pp axes (linear for |v| <= 1 pp; axis labels say 'symlog'). Vertical bars: 95% t interval of the
       inflation; tau-hat has no interval in the source and is a point. NEW: colour = cohort (palette 'cohort'), shape =
       cohort (as R23C+), fill = stage (solid cohort colour = prospective; 40 % tint with cohort-colour edge =
       exploratory/secondary). Grey ring = most participants identity-dominated. NEW (V10): a zoom inset below the
       panel repeats, on log axes, the 12 cells of the W1000/DW cluster (same values, no jitter; every point is also in
       the main panel); route labels sit next to their points without crossing leaders. No fitted or equality line.
    b  recovery error (estimator - specified reference) of E* and MIX, cohort mean and 95% t interval, for the same 29
       rows as R23C+ (14 classical confirmatory cells from reports/r18/aggregate/C1_{lee2019,dreyer2023}_tests.json incl.
       the four TS+1NN MIX values; 15 prospective rows of T_recovery_cells). NEW: E* = indigo disc and interval, MIX =
       ochre diamond with a dark-ochre edge and interval (palette 'estimator'); a thin cohort-colour strip beside each
       group heading; the leaky tick is labelled 'leaky score - reference' (it is A0 - reference, not an absolute score);
       the status key sits above the status column (V10). Grey rows, status glyphs and the zero line are neutral.
       K2 review fixes: zoom inset enlarged (49.5 x 30 mm), markers 0.8x, drawn in a fixed cohort order (Dreyer2023 on
       top); the panel-a box is padded per side only as far as zoomed markers reach; route labels 'HS-Stroke row' /
       'HS-Stroke waveform' (R23C+ wording), zoom label 'HS-Stroke waveform' placed from the data (no DW/W1000 labels:
       those cells interleave); status key glyphs on the status column; marker
       overlaps and interval visibility are measured and written to qa/ (reported, not hidden).
  figures/figS_estar_inventory  supplement \\label{fig:estar-inventory}: all 64 E* errors of
       R23B/tables/T_Estar_errors_all_cells.tsv with the 95% t interval read from the same key path; identity-dominated
       cells (source flag) on grey rows. NEW: E* in the estimator colour (indigo) for discs and intervals; cohort strips
       beside the group headings, as in Figure 4b; key adds the cohort strips.
Values are converted to percentage points (x 100) once, at plotting; every artist is read back and compared exactly,
and the drawn colours are recorded per element (R23C_COLOR/figures/PLOTTED_*.tsv).

Run from the repository root:
  "<fixed interpreter>" -I -B \
      publication/label_auditing_r23_20261209/R23C_COLOR/scripts/r23d_fig_recovery.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r23e_style as st  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.transforms import blended_transform_factory, offset_copy  # noqa: E402

st.setup()
plt = st.plt
C, M, FS, LW, MK = st.C, st.M, st.FS, st.LW, st.MK
SRC_REC = st.REL + "R23B/tables/T_recovery_cells_unrounded.tsv"
SRC_EST = st.REL + "R23B/tables/T_Estar_errors_all_cells.tsv"
SRC_C1 = {"Lee2019": "reports/r18/aggregate/C1_lee2019_tests.json",
          "Dreyer2023": "reports/r18/aggregate/C1_dreyer2023_tests.json"}
DN = {"MDM": "MDM", "CSPLDA": "CSP+LDA", "TSLR": "TS+LR", "TSSVM": "TS+SVM", "TS1NN": "TS+1NN", "TSMLP": "TS+MLP",
      "EEGNet": "EEGNet", "Shallow": "ShallowConvNet", "KNN": "band power 5-NN", "LR": "band power LR",
      "SVM": "band power SVM"}
# panel a cohort glyphs never reuse the estimator glyphs of panel b (circle = E*, diamond = MIX, tick = leaky)
SHAPE = {"Dreyer2023": "s", "Lee2019": "v", "DEAP valence": "p", "DEAP arousal": "p", "HS-Stroke": "^"}
COHORT_KEY = {"Dreyer2023": "Dreyer2023", "Lee2019": "Lee2019", "DEAP valence": "DEAP", "DEAP arousal": "DEAP",
              "HS-Stroke": "HS-Stroke"}
RING = st.pal("neutral", "dominated_ring")
ESTAR = st.pal("estimator", "E*")
MIX_FACE = st.pal("estimator", "MIX")
MIX_LINE = st.pal("estimator", "MIX_line")
LEAKY = st.pal("route_role", "leaky")
ROUTE_ORDER = ["W500", "W1000", "N2000", "Sout", "DW", "HR"]
DEC_ORDER = ["MDM", "CSPLDA", "TSLR", "TSSVM", "TSMLP", "TS1NN", "KNN", "LR", "SVM", "EEGNet", "Shallow"]
LANES = st.CFG["interval_lanes"]
BASELINE_GEOMETRY = os.environ.get("R23E_CI_GEOMETRY", "") == "baseline"
if BASELINE_GEOMETRY and not st.DRAFT:
    raise SystemExit("R23E_CI_GEOMETRY=baseline is for scratch measurement only (set R23E_DRAFT)")
GEO = dict(LANES["baseline_geometry"]) if BASELINE_GEOMETRY else dict(LANES)
if BASELINE_GEOMETRY:
    GEO.update({"lane_gap_mm": None})
TICK_MS = GEO.get("leaky_tick_ms") or (5.0 + 2.4)   # D4 review (data/visual F1): R23D tick 5.0 pt so it stays clear of
# both interval lanes; the baseline geometry keeps the R23C++ tick (marker size 5.0 + 2.4 pt)
ZOOM = (11.0, 27.0, 4.4, 10.0)   # panel-a zoom window (pp): tau-hat 11-27, inflation 4.4-10.0 (W1000 / DW / HR waveform);
# K2 re-review R-2: the inflation range was 4.2-11.5; tightened to the zoomed intervals (4.52-9.48) so the box clears
# the Lee2019 W500 EEGNet marker (12.27 pp) that is not in the zoom; the selection is unchanged (12 cells)


def cohort_of_group(g):
    """Cohort palette key of a group heading (Figure 4b, S2)."""
    for k in ("Lee2019", "Dreyer2023", "DEAP", "HS-Stroke"):
        if g.startswith(k):
            return k
    raise SystemExit(f"no cohort for group {g!r}")


def cohort_colours(cohort_row, prospective):
    """(face, edge/line) of a panel-a cell: solid cohort colour for prospective, tint + cohort edge otherwise."""
    key = COHORT_KEY[cohort_row]
    hexc = st.pal("cohort", key)
    return (hexc if prospective else st.pal("cohort", key, "tint")), hexc


def design_key(cell):
    """One row order for Figure 4b and Supplementary Figure S2: route, decoder, then unit (row before waveform)."""
    parts = cell.split("|")
    unit = 1 if "waveform" in parts else 0
    return (ROUTE_ORDER.index(parts[0]), DEC_ORDER.index(parts[-1]), unit)


DOM = C["dominated_band"]
GLYPH = {"recovered": "✓", "not recovered": "✗", "excluded": "⊘", "interval contradicted": "≠",
         "rule not applied": "–"}
GRID_X = (-10, -5, 5, 10)
XLIM_B = (-10.5, 12.5)
MIX_NEW = {("Lee2019", "W500|TS1NN"), ("Lee2019", "W1000|TS1NN"), ("Dreyer2023", "W500|TS1NN"),
           ("Dreyer2023", "W1000|TS1NN")}


def row_guides(ax, spans):
    """Zero line and x grid drawn only over each group's data rows, so no line crosses a group heading."""
    for y_top, y_bot in spans:
        for gx in GRID_X:
            ax.plot([gx, gx], [y_bot, y_top], color=C["grid"], lw=LW["grid"], zorder=0.5)
        ax.plot([0, 0], [y_bot, y_top], color=C["ink"], lw=LW["zero_line"], zorder=1)


def rec_rows():
    rows = st.tsv(SRC_REC)
    if len(rows) != 24:
        raise SystemExit("T_recovery_cells must have 24 rows")
    return rows


def cell_label(cell):
    parts = cell.split("|")
    unit = " row" if "row" in parts else " waveform" if "waveform" in parts else ""
    return f"{parts[0]} {DN[parts[-1]]}{unit}"


def classical_rows():
    out = []
    for coh in ("Lee2019", "Dreyer2023"):
        c3 = st.jload(SRC_C1[coh])["C3"]
        for sec in ("cells", "identity_dominated_reference_cells"):
            for cell, c in c3[sec].items():
                n = c["E_star"]["error"]["n"]
                nd = c["n_identity_dominated"]
                excluded = sec == "identity_dominated_reference_cells" or bool(c.get("excluded_as_identity_dominated"))
                if sec == "identity_dominated_reference_cells" and not c.get("excluded_as_identity_dominated"):
                    raise SystemExit(f"{coh} {cell}: reference cell not flagged excluded")
                if sec == "identity_dominated_reference_cells" and (coh, cell) not in MIX_NEW:
                    raise SystemExit(f"unexpected identity-dominated reference cell {coh} {cell}")
                status = ["excluded"] if excluded else ["recovered" if c.get("recovered") else "not recovered"]
                if c["mixture"]["error"]["n"] != n:
                    raise SystemExit(f"{coh} {cell}: MIX n differs from E* n")
                out.append({"group": f"{coh} classical, confirmatory ({n})", "n": n, "label": cell_label(cell),
                            "estar": c["E_star"]["error"], "mix": c["mixture"]["error"], "status": status,
                            "nd": nd, "dominated_majority": nd > n / 2, "mix_new": (coh, cell) in MIX_NEW,
                            "leaky": c["leaky"]["error"]["mean"], "leaky_kp": f"/C3/{sec}/{cell}/leaky/error/mean",
                            "src": SRC_C1[coh], "kp": f"/C3/{sec}/{cell}", "cell": cell})
    out.sort(key=lambda r: (r["group"].startswith("Dreyer"), design_key(r["cell"])))
    if sum(r["mix_new"] for r in out) != 4:
        raise SystemExit("expected four TS+1NN identity-dominated reference cells")
    return out


def network_rows(rows):
    out = []
    grp = {"Dreyer2023": "Dreyer2023 networks, prospective", "DEAP valence": "DEAP valence, prospective",
           "HS-Stroke": "HS-Stroke, prospective"}
    for r in rows:
        if r["status"] != "prospective":
            continue
        n, nd = int(r["n"]), int(r["n_identity_dominated"])
        if r["Estar_recovered"] in ("True", "False"):
            status = ["recovered" if r["Estar_recovered"] == "True" else "not recovered"]
            if r["interval_contradicted"] == "True":
                status.append("interval contradicted")
        elif r["Estar_recovered"] == "":
            status = ["interval contradicted" if r["interval_contradicted"] == "True" else "rule not applied"]
        else:
            raise SystemExit(f"unexpected Estar_recovered {r['Estar_recovered']!r}")
        out.append({"group": f"{grp[r['cohort']]} ({n})", "n": n, "label": cell_label(r["cell"]),
                    "estar": {"mean": float(r["Estar_err_mean"]), "lo": float(r["Estar_err_lo"]),
                              "hi": float(r["Estar_err_hi"])},
                    "mix": {"mean": float(r["MIX_err_mean"]), "lo": float(r["MIX_err_lo"]),
                            "hi": float(r["MIX_err_hi"])},
                    "status": status, "nd": nd, "dominated_majority": nd > n / 2, "mix_new": False,
                    "leaky": float(r["inflation_mean"]), "leaky_kp": f"{r['source']} {r['cell']} (inflation_mean)",
                    "src": SRC_REC, "kp": f"{r['source']} {r['cell']}", "cell": r["cell"]})
    if [design_key(r["cell"]) for r in out if r["group"].startswith("DEAP")] != sorted(
            design_key(r["cell"]) for r in out if r["group"].startswith("DEAP")):
        raise SystemExit("prospective rows are not in design order")
    return out


def readback(prov, drawn):
    """x read-back is exact (marker = source mean; interval ends = source limits); the interval lane must sit at its
    declared offset from the marker (st.seg_point_offset)."""
    for row, (seg, pt, ldy) in zip(prov, drawn):
        px, x0, x1, py, cy = st.seg_point_offset(seg, pt, ldy)
        ok = px == row["source_point"] and x0 == row["source_lo"] and x1 == row["source_hi"]
        row.update({"x_point": px, "x_lo": x0, "x_hi": x1, "y": py, "ci_y": cy, "readback_equal": ok,
                    **st.colours_of(pt, seg)})
        if not ok:
            raise SystemExit(f"readback mismatch {row['element']}")


ZORDER_COHORT = {"DEAP valence": 3.0, "DEAP arousal": 3.0, "HS-Stroke": 3.2, "Lee2019": 3.4, "Dreyer2023": 3.6}
ZOOM_MS = 0.8                      # zoom-inset marker scale (K2 review V-1)
QA_ROWS = {"overlap": [], "intervals": []}
PT_MM = 25.4 / 72.0


def to_pt(ax, x, y):
    return ax.transData.transform((x, y)) * 72.0 / ax.figure.dpi


def lens_fraction(d, r1, r2):
    """Overlap area of two discs (radii r1, r2, centre distance d) as a fraction of the smaller disc."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0
    a1 = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    a3 = 0.5 * math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return (a1 + a2 - a3) / (math.pi * min(r1, r2) ** 2)


def record_overlaps(name, panel, ax, items, zoom_cells=()):
    """items: (cell label, marker artist) in drawing order. A marker's footprint is approximated by a disc of
    diameter = marker size (pt). Every overlapping pair is recorded with the marker drawn on top."""
    cen = []
    for order, (lab, a) in enumerate(items):
        cen.append((lab, to_pt(ax, a.get_xdata()[0], a.get_ydata()[0]), a.get_markersize() / 2.0,
                    (a.get_zorder(), order)))
    for i in range(len(cen)):
        for j in range(i + 1, len(cen)):
            (la, pa, ra, za), (lb, pb, rb, zb) = cen[i], cen[j]
            d = float(math.hypot(*(pa - pb)))
            f = lens_fraction(d, ra, rb)
            if f <= 0:
                continue
            QA_ROWS["overlap"].append({
                "figure": name, "panel": panel, "cell_a": la, "cell_b": lb,
                "centre_distance_mm": round(d * PT_MM, 3), "diameter_a_mm": round(2 * ra * PT_MM, 3),
                "diameter_b_mm": round(2 * rb * PT_MM, 3), "overlap_fraction_of_smaller": round(f, 3),
                "drawn_on_top": la if za > zb else lb,
                "both_repeated_in_zoom": (la in zoom_cells and lb in zoom_cells) if panel == "a" else ""})


OCCLUDERS = {}        # id(axes) -> artists that can cover an interval (markers, leaky ticks)
ROW_BOUNDS = []
HALO_PT = 1.9         # white halo of the leaky tick (linewidth of its path effect)


def outside_pt(a, ax, x, y):
    """Signed distance (pt) of the data point (x, y) outside the footprint of marker artist a (negative = inside).
    Disc: radius ms/2 + mew/2; diamond 'D': |dx| + |dy| <= 0.7071 ms + mew/2 (L1, scaled to a distance);
    tick '|': half-width (mew + halo)/2, half-height ms/2; arrow '>': disc of radius ms/2 + mew/2."""
    cx, cy = to_pt(ax, a.get_xdata()[0], a.get_ydata()[0])
    px, py = to_pt(ax, x, y)
    dx, dy = abs(px - cx), abs(py - cy)
    ms, mew, mk = a.get_markersize(), a.get_markeredgewidth(), a.get_marker()
    if mk == "D":
        h = 0.5 ** 0.5 * ms + mew / 2.0          # centre-to-vertex distance
        if dx + dy <= h:                          # inside: negative distance to the nearest edge
            return (dx + dy - h) / 2 ** 0.5
        if dx - dy > h:                           # nearest point is the vertex on the x axis
            return math.hypot(dx - h, dy)
        if dy - dx > h:                           # nearest point is the vertex on the y axis
            return math.hypot(dx, dy - h)
        return (dx + dy - h) / 2 ** 0.5           # nearest point is on an edge
    if mk == "|":
        w, h = (mew + HALO_PT) / 2.0, ms / 2.0
        ox, oy = dx - w, dy - h
        return math.hypot(ox, oy) if ox > 0 and oy > 0 else max(ox, oy)
    return math.hypot(dx, dy) - (ms / 2.0 + mew / 2.0)


def record_intervals(name, panel, ax, prov_rows, drawn):
    """Interval visibility in two dimensions. An interval end point is visible if it lies at least 0.5 pt outside
    every marker or tick drawn above the interval (higher zorder); 'own_marker' repeats the R23C++ rule (does the end
    point clear its own marker by 0.5 pt?) in two dimensions, so with the R23C++ geometry (interval through the marker
    centre, below it) it reproduces the R23C++ counts exactly. 'covered_fraction' is the share of the interval length
    inside any marker footprint, whatever the drawing order (sampled at 200 points)."""
    occ_all = [a for a in OCCLUDERS.get(id(ax), [])]
    for row, (seg, pt, _ldy) in zip(prov_rows, drawn):
        (lo, hi), y = seg.get_xdata(), seg.get_ydata()[0]
        z = seg.get_zorder()
        above = [a for a in occ_all if a.get_zorder() > z]
        own = [outside_pt(pt, ax, v, y) >= 0.5 for v in (lo, hi)]
        ends = [all(outside_pt(a, ax, v, y) >= 0.5 for a in above) for v in (lo, hi)]
        by = sorted({("own marker" if a is pt else ("leaky tick" if a.get_marker() in "|>" else "other marker"))
                     for a in above for v in (lo, hi) if outside_pt(a, ax, v, y) < 0.5})
        xs = [lo + (hi - lo) * k / 199.0 for k in range(200)]
        cov = sum(1 for xv in xs if any(outside_pt(a, ax, xv, y) < 0 for a in occ_all)) / 200.0
        plo, phi = to_pt(ax, lo, y)[0], to_pt(ax, hi, y)[0]
        r_own = {"o": 0.5, "D": 0.5 ** 0.5}[pt.get_marker()] * pt.get_markersize() + pt.get_markeredgewidth() / 2.0
        # D4 review (data/visual F1, F2): clearance of the bar from every leaky tick of the axes (bar half-width
        # included; the tick's white halo counted in its width), and gap of each end point from the zero line's edge
        ticks = [a for a in occ_all if a.get_marker() == "|"]
        tick_clear = min((outside_pt(a, ax, xv, y) for a in ticks for xv in xs + [lo, hi]), default=None)
        x0 = to_pt(ax, 0.0, y)[0]
        zgap = min(abs(v - x0) for v in (plo, phi)) - LW["zero_line"] / 2.0
        QA_ROWS["intervals"].append({
            "figure": name, "panel": panel, "row": row["row_label"], "series": row["series"],
            "geometry": "baseline (R23C++)" if BASELINE_GEOMETRY else "R23D lanes",
            "interval_mm": round((phi - plo) * PT_MM, 3), "marker_width_mm": round(2 * r_own * PT_MM, 3),
            "lane_offset_mm": round(_ldy, 4),
            "own_marker_rule": ("both ends" if all(own) else "one end" if any(own) else "hidden under the marker"),
            "end_points_visible": sum(ends), "occluded_by": "; ".join(by) or "none",
            "covered_fraction": round(cov, 3),
            "tick_clearance_pt": "" if tick_clear is None else round(tick_clear - CI_LW / 2.0, 2),
            "zero_line_end_gap_pt": round(zgap, 2),
            "end_within_0.5pt_of_zero_line": "yes" if zgap < 0.5 else "no",
            "visible": "both ends" if all(ends) else "one end" if any(ends) else "hidden under the marker"})


def check_ticks_clear():
    """D4 review (data/visual F1): in the R23D geometry no Figure 4b bar touches a leaky tick (clearance >= 0.5 pt)."""
    if BASELINE_GEOMETRY:
        return
    bad = [r for r in QA_ROWS["intervals"] if r["tick_clearance_pt"] != "" and r["tick_clearance_pt"] < 0.5]
    if bad:
        raise SystemExit(f"interval bar within 0.5 pt of a leaky tick: {bad[0]['row']} {bad[0]['series']}")


def check_lanes_in_rows():
    """Every interval lane and its marker stay inside their own row (Figure 4b, S2)."""
    for name, panel, y0, y1, seg, pt in ROW_BOUNDS:
        cy = seg.get_ydata()[0]
        hw = CI_LW * PT_MM / 2.0
        hm = half_height_mm(pt.get_marker(), pt.get_markersize(), pt.get_markeredgewidth())
        my = pt.get_ydata()[0]
        if not (y0 <= cy - hw and cy + hw <= y1 and y0 <= my - hm and my + hm <= y1):
            if not BASELINE_GEOMETRY:
                raise SystemExit(f"{name} {panel}: interval lane or marker outside its row")


def write_qa_tables():
    out = st.DRAFT or os.path.join(st.RCC, "qa")
    for key, fn in (("overlap", "marker_overlap.tsv"), ("intervals", "interval_visibility.tsv")):
        rows = QA_ROWS[key]
        cols = list(rows[0].keys())
        with open(os.path.join(out, fn), "w", encoding="utf-8") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join(str(r[c]) for c in cols) + "\n")


def layout_groups(rows, top, row_h, head_h):
    groups = []
    for r in rows:
        if not groups or groups[-1][0] != r["group"]:
            groups.append((r["group"], []))
        groups[-1][1].append(r)
    y, ypos, heads, spans = top, [], [], []
    for g, rs in groups:
        y -= head_h
        heads.append((g, y + head_h * 0.38))
        y_top = y
        for r in rs:
            y -= row_h
            ypos.append((r, y + row_h / 2))
        spans.append((y_top, y))
    return ypos, heads, spans, y


def cohort_strips(fig, heads, spans, x, head_h, name, strips):
    """Thin cohort-colour strip from a group heading down to its last row (Figure 4b, S2)."""
    W, H = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    for (g, yh), (y_top, y_bot) in zip(heads, spans):
        coh = cohort_of_group(g)
        hexc = st.pal("cohort", coh)
        y1 = y_top + head_h * 0.80
        p = plt.Rectangle((x / W, (y_bot + 0.3) / H), 0.9 / W, (y1 - y_bot - 0.3) / H, facecolor=hexc, lw=0,
                          transform=fig.transFigure, zorder=1)
        p.set_gid(f"strip|{coh}|{g}")
        fig.add_artist(p)
        strips.append({"figure": name, "group": g, "cohort": coh, "colour": st.hexkey(p.get_facecolor())})


def error_axes(fig, x_ax, w_ax, bottom, top, spans, xlabel):
    ax = st.axes_mm(fig, x_ax, bottom, w_ax, top - bottom)
    ax.set_ylim(bottom, top)
    ax.set_xlim(*XLIM_B)
    st.clean(ax, grid_axis=None)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks([])
    row_guides(ax, spans)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xticklabels(["−10", "−5", "0", "5", "10"])
    ax.set_xlabel(xlabel, labelpad=2, linespacing=1.15)
    return ax


ESTIMATOR_STYLE = {"estar": dict(marker="o", ms=GEO["estar_ms"], mfc=ESTAR, mec=ESTAR, line=ESTAR, mew=GEO["estar_mew"]),
                   "mix": dict(marker="D", ms=GEO["mix_ms"], mfc=MIX_FACE, mec=MIX_LINE, line=MIX_LINE,
                               mew=GEO["mix_mew"])}
CI_LW = GEO["interval_lw_pt"]
CI_Z = GEO["interval_zorder"]


def half_height_mm(marker, ms, mew):
    """Vertical half-extent of a drawn marker (disc: ms/2 + mew/2; diamond 'D': 0.7071 ms + mew/2), in mm."""
    return ({"o": 0.5, "D": 0.5 ** 0.5}[marker] * ms + mew / 2.0) * PT_MM


def lane_dy(est):
    """Offset (mm) of the interval lane from its marker: 0 in the baseline geometry; otherwise just outside the
    marker, E* above and MIX below."""
    if BASELINE_GEOMETRY:
        return 0.0
    sty = ESTIMATOR_STYLE[est]
    d = half_height_mm(sty["marker"], sty["ms"], sty["mew"]) + GEO["lane_gap_mm"] + CI_LW * PT_MM / 2.0
    return d if est == "estar" else -d


def panel_b(fig, rows_b, x_lab, x_ax, w_ax, x_stat, top, row_h, head_h, prov, name, strips):
    # R23D: rows keep the R23C++ height; markers and interval lanes from GEO
    ypos, heads, spans, bottom = layout_groups(rows_b, top, row_h, head_h)
    ax = error_axes(fig, x_ax, w_ax, bottom, top, spans, "estimator − reference (pp), 95% $t$ CI")
    head_txt = [st.text_mm(fig, x_lab, yy, g, va="center", ha="left", fontweight="bold") for g, yy in heads]
    cohort_strips(fig, heads, spans, x_lab - 1.9, head_h, name, strips)
    drawn, lab_txt, glyphs, leaky_drawn = [], [], [], []
    for r, yy in ypos:
        lab_txt.append(st.text_mm(fig, x_lab + 2.0, yy, r["label"], va="center", ha="left"))
        gx = x_stat
        for s_ in r["status"]:
            t = st.text_mm(fig, gx, yy, GLYPH[s_], va="center", ha="center", fontsize=FS["annotation"] + 1)
            t.set_gid(f"status|{r['group']}|{r['label']}|{s_}")
            glyphs.append((r, s_))
            gx += 3.4
        if r["dominated_majority"]:
            ax.axhspan(yy - row_h / 2, yy + row_h / 2, color=DOM, lw=0, zorder=0)
            Wm, Hm = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
            fig.add_artist(plt.Rectangle(((x_stat - 2.2) / Wm, (yy - row_h / 2) / Hm), (Wm - x_stat + 2.2) / Wm,
                                         row_h / Hm, color=DOM, lw=0, zorder=0, transform=fig.transFigure))
            st.text_mm(fig, gx - 1.2, yy, f"{r['nd']}/{r['n']}", va="center", ha="left", color=C["ink_secondary"])
        lk = 100 * r["leaky"]
        if lk < XLIM_B[0]:
            raise SystemExit(f"leaky error below the axis: {r['label']}")
        off = lk > XLIM_B[1]
        lx = XLIM_B[1] - 0.35 if off else lk
        tk, = ax.plot([lx], [yy], marker=">" if off else "|", ms=(MK["size"] - 2.2) if off else TICK_MS,
                      mfc=LEAKY, mec=LEAKY, mew=1.1, ls="none", zorder=3.5,
                      path_effects=[pe.withStroke(linewidth=1.9, foreground="white")])   # above the E* disc and
        # the zero line, with a white halo, so a leaky score near the reference stays visible (N2000 rows)
        leaky_drawn.append((r, tk, lk, off))
        OCCLUDERS.setdefault(id(ax), []).append(tk)
        mdy = GEO["fig4b_marker_dy_mm"]
        for est, dy in (("estar", mdy), ("mix", -mdy)):
            v = r[est]
            sty = ESTIMATOR_STYLE[est]
            m, lo, hi = 100 * v["mean"], 100 * v["lo"], 100 * v["hi"]
            if not (XLIM_B[0] < lo and hi < XLIM_B[1]):
                raise SystemExit(f"interval outside the axis: {r['label']} {est}")
            ldy = lane_dy(est)
            seg, = ax.plot([lo, hi], [yy + dy + ldy, yy + dy + ldy], color=sty["line"], lw=CI_LW, zorder=CI_Z,
                           solid_capstyle="butt")
            pt, = ax.plot([m], [yy + dy], marker=sty["marker"], ms=sty["ms"], mfc=sty["mfc"], mec=sty["mec"],
                          mew=sty["mew"], ls="none", zorder=3)
            drawn.append((seg, pt, ldy))
            ROW_BOUNDS.append((name, "b", yy - row_h / 2, yy + row_h / 2, seg, pt))
            elem = f"{r['src']}{r['kp']}" if r["src"] != SRC_REC else r["kp"]
            new = est == "mix" and r["mix_new"]
            prov.append({"figure": name, "panel": "b", "element": f"{elem}|{est}",
                         "series": "E*" if est == "estar" else "MIX", "row_label": f"{r['group']} | {r['label']}",
                         "quantity": "recovery error, estimator - reference (pp), cohort mean, 95% t interval"
                                     + ("; NEW in R23C+: MIX of an excluded identity-dominated reference cell "
                                        "(displayed, not used for classification)" if new else ""),
                         "marker": sty["marker"], "filled": True, "transform": "x 100",
                         "semantic": "estimator:" + ("E*" if est == "estar" else "MIX"),
                         "source": r["src"], "source_sha256": st.sha256(r["src"]),
                         "key_path": (f"{r['kp']}/{'E_star' if est == 'estar' else 'mixture'}/error"
                                      if r["src"] != SRC_REC else
                                      f"{r['kp']} ({'Estar' if est == 'estar' else 'MIX'}_err_mean/lo/hi)"),
                         "source_point": m, "source_lo": lo, "source_hi": hi})
    st.assert_fits(fig, lab_txt, x_ax - 0.5, "row label")
    st.assert_fits(fig, head_txt, x_stat - 3.0, "group heading")
    for r, tk, lk, off in leaky_drawn:
        px = float(tk.get_xdata()[0])
        ok = (px == XLIM_B[1] - 0.35 and tk.get_marker() == ">") if off else (px == lk and tk.get_marker() == "|")
        if not ok:
            raise SystemExit(f"leaky readback mismatch {r['label']}")
        elem = f"{r['src']}{r['kp']}" if r["src"] != SRC_REC else r["kp"]
        prov.append({"figure": name, "panel": "b", "element": f"{elem}|leaky", "series": "leaky",
                     "row_label": f"{r['group']} | {r['label']}",
                     "quantity": "leaky-score error A0 - reference (pp) = inflation, cohort mean (point only)"
                                 + ("; beyond the axis: drawn as an arrow at the right edge" if off else ""),
                     "marker": ">" if off else "|", "filled": True,
                     "transform": "x 100" + ("; clipped to the axis edge (arrow)" if off else ""),
                     "semantic": "route_role:leaky",
                     "source": r["src"], "source_sha256": st.sha256(r["src"]), "key_path": r["leaky_kp"],
                     "source_point": lk, "source_lo": "", "source_hi": "", "x_point": px, "x_lo": "", "x_hi": "",
                     "y": float(tk.get_ydata()[0]), "readback_equal": True, **st.colours_of(tk)})
    return ax, drawn, glyphs


def symlog_axis(ax, which, top=100):
    getattr(ax, f"set_{which}scale")("symlog", linthresh=1.0, linscale=0.6)
    ticks = [v for v in (-1, 0, 1, 3, 10, 30, 100) if v <= top]     # no tick label outside the axis range
    getattr(ax, f"set_{which}ticks")(ticks)
    getattr(ax, f"set_{which}ticklabels")([str(v).replace("-", "−") for v in ticks])


def draw_cell(ax, r, zorder=3, ms_scale=1.0, lw=0.7):
    x = 100 * float(r["tau_mean"])
    y, lo, hi = 100 * float(r["inflation_mean"]), 100 * float(r["inflation_lo"]), 100 * float(r["inflation_hi"])
    prospective = r["status"] == "prospective"
    face, edge = cohort_colours(r["cohort"], prospective)
    seg, = ax.plot([x, x], [lo, hi], color=edge, lw=lw, zorder=zorder - 1)
    pt, = ax.plot([x], [y], marker=SHAPE[r["cohort"]],
                  ms=(MK["size"] + (0.4 if "DEAP" in r["cohort"] else 0)) * ms_scale, mfc=face, mec=edge,
                  mew=0.8, ls="none", zorder=zorder)
    return seg, pt, x, y, lo, hi, prospective


# ------------------------------------------------------------------------------------- R23E V19 (Figure 4a overlay)
OVL = dict(st.CFG.get("fig4a_overlay", {"enabled": False}))
if st.DRAFT and os.environ.get("R23E_FIG4A_OVERLAY") in ("0", "1"):      # scratch measurement of both states only
    OVL["enabled"] = os.environ["R23E_FIG4A_OVERLAY"] == "1"
FIG4A_VIS = []


def _marker_profile(pt):
    """Outer vertical extents (pt, edge included) of a marker above/below its centre and its half-width at height h."""
    from matplotlib.markers import MarkerStyle
    mst = MarkerStyle(pt.get_marker())
    v = mst.get_path().transformed(mst.get_transform()).vertices * pt.get_markersize()
    ew = pt.get_markeredgewidth() / 2.0
    poly = list(zip(v[:, 0], v[:, 1]))

    fy0, fy1 = v[:, 1].min(), v[:, 1].max()

    def half_width(h):          # outline half-width at height h: face polygon (height clamped into the face) + half edge
        hc = min(max(h, fy0 + 1e-9), fy1 - 1e-9)
        xs = []
        for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
            if (y0 - hc) * (y1 - hc) <= 0 and y0 != y1:
                xs.append(x0 + (hc - y0) * (x1 - x0) / (y1 - y0))
        return (max(xs) - min(xs)) / 2.0 + ew if xs else ew
    return v[:, 1].max() + ew, -v[:, 1].min() + ew, half_width


def fig4a_overlay(ax, r, seg, pt, x, y, lo, hi, prospective):
    """R23E V19: an inflation interval end that lies inside its own marker is shown by redrawing the part of the
    interval that the marker covers ON TOP of the marker, in the higher-contrast of white and ink (WCAG vs the face).
    The overlay never leaves the marker outline (no new overlap); values, marker sizes and all other geometry are
    unchanged. Every panel-a cell is measured (R23E/qa/fig4a_interval_visibility.tsv); an end within 0.5 pt of the
    marker outline is reported as a residual (visible, but not separable from the outline)."""
    fig = ax.figure
    px_pt = fig.dpi / 72.0
    _, yc = ax.transData.transform((x, y))
    _, ylo = ax.transData.transform((x, lo))
    _, yhi = ax.transData.transform((x, hi))
    top, bot, half_width = _marker_profile(pt)
    below, above = (yc - ylo) / px_pt, (yhi - yc) / px_pt
    hid_lo, hid_hi = below <= bot, above <= top
    face = pt.get_markerfacecolor()
    face_hex = st.hexkey(face) if isinstance(face, str) else "#%02X%02X%02X" % tuple(int(round(255 * c)) for c in face[:3])
    col, cr = max(((c, st.contrast(c, face_hex)) for c in (C["white"], C["ink"])), key=lambda t: t[1])
    drawn = False
    lw = OVL.get("lw_pt", 0.6)
    a_pt, b_pt = (-below if hid_lo else -bot), (above if hid_hi else top)     # overlay span relative to centre (pt)
    inside = all(half_width(h) >= lw / 2.0 + 0.2 for h in (a_pt, b_pt, 0.0)) if (hid_lo or hid_hi) else ""
    if OVL.get("enabled") and (hid_lo or hid_hi):
        if not inside:
            raise SystemExit(f"Figure 4a overlay would leave the marker outline: {r['cohort']} {r['cell']}")
        inv = ax.transData.inverted()
        y_a = inv.transform((0, yc + a_pt * px_pt))[1]
        y_b = inv.transform((0, yc + b_pt * px_pt))[1]
        ax.plot([x, x], [y_a, y_b], color=col, lw=lw, zorder=pt.get_zorder() + 0.05, solid_capstyle="butt")
        drawn = True

    def state(hidden, dist, ext):
        if not hidden:
            return "outside marker (bar)"
        margin = ext - dist
        if not drawn:
            return f"hidden behind marker ({margin:.2f} pt inside outline)"
        return ("over marker (overlay)" if margin >= 0.5 else
                f"over marker, {margin:.2f} pt from outline (residual)")
    FIG4A_VIS.append({"cell": f"{r['cohort']} {r['cell']}", "status": r["status"],
                      "interval_length_pt": round((yhi - ylo) / px_pt, 3), "lower_end_below_centre_pt": round(below, 3),
                      "upper_end_above_centre_pt": round(above, 3), "marker_outer_below_pt": round(bot, 3),
                      "marker_outer_above_pt": round(top, 3), "lower_end": state(hid_lo, below, bot),
                      "upper_end": state(hid_hi, above, top), "overlay": drawn, "overlay_colour": col if drawn else "",
                      "overlay_contrast_vs_face": round(cr, 2) if drawn else "", "overlay_inside_outline": inside})


def write_fig4a_visibility():
    import csv as _csv
    out = st.DRAFT or os.path.join(st.RCC, "qa")
    with open(os.path.join(out, "fig4a_interval_visibility.tsv"), "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(FIG4A_VIS[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(FIG4A_VIS)


def scatter_panel(ax, rows, prov, name, panel="a"):
    st.clean(ax, grid_axis=None)
    ax.grid(color=C["grid"], lw=LW["grid"])
    ax.set_axisbelow(True)
    drawn, rings = [], []
    if panel == "a":
        symlog_axis(ax, "x")
        symlog_axis(ax, "y", top=60)
        ax.set_xlim(-1.6, 130)
        ax.set_ylim(-1.6, 60)
        ax.axvline(0, color=C["ink"], lw=LW["zero_line"], zorder=1)
        ax.axhline(0, color=C["ink"], lw=LW["zero_line"], zorder=1)
        sel = rows
    else:   # zoom inset: same values on log axes, only the cells inside the window
        x0, x1, y0, y1 = ZOOM
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.minorticks_off()
        ax.set_xticks([12, 15, 20, 25])
        ax.set_xticklabels(["12", "15", "20", "25"])
        ax.set_yticks([5, 6, 8, 10])
        ax.set_yticklabels(["5", "6", "8", "10"])
        ax.tick_params(pad=1.5)
        sel = [r for r in rows if x0 <= 100 * float(r["tau_mean"]) <= x1
               and y0 <= 100 * float(r["inflation_mean"]) <= y1]
        for r in sel:
            if not (y0 <= 100 * float(r["inflation_lo"]) and 100 * float(r["inflation_hi"]) <= y1):
                raise SystemExit(f"zoom interval clipped: {r['cell']}")
    for r in sel:
        if panel == "a" and int(r["n_identity_dominated"]) > int(r["n"]) / 2:
            x = 100 * float(r["tau_mean"])
            y = 100 * float(r["inflation_mean"])
            ax.plot([x], [y], marker="o", ms=MK["size"] + 5.0, mfc=DOM, mec=RING, mew=0.6, ls="none", zorder=1.5)
            rings.append(r["cohort"] + " " + r["cell"])
        seg, pt, x, y, lo, hi, prospective = draw_cell(ax, r, zorder=ZORDER_COHORT[r["cohort"]],
                                                       ms_scale=1.0 if panel == "a" else ZOOM_MS)
        drawn.append((seg, pt, x, y, lo, hi))
        if panel == "a":
            fig4a_overlay(ax, r, seg, pt, x, y, lo, hi, prospective)
        coh = COHORT_KEY[r["cohort"]]
        prov.append({"figure": name, "panel": panel,
                     "element": f"{r['source']}|{r['cell']}" + ("" if panel == "a" else "|zoom"),
                     "series": r["cohort"],
                     "row_label": f"{r['cohort']} {cell_label(r['cell'])} ({r['status']})",
                     "quantity": "scatter: x_point/x_lo/x_hi = inflation (pp) and its 95% t interval (vertical axis); "
                                 "y = own-label effect tau-hat (pp, horizontal axis, no interval)"
                                 + ("" if panel == "a" else "; zoom inset: repeats a panel-a cell on log axes"),
                     "marker": SHAPE[r["cohort"]], "filled": "solid" if prospective else "tint",
                     "semantic": f"cohort:{coh}" + ("" if prospective else ":tint"),
                     "transform": "x 100; symlog axes (linear |v| <= 1 pp)" if panel == "a" else "x 100; log axes",
                     "source": SRC_REC, "source_sha256": st.sha256(SRC_REC),
                     "key_path": f"{r['source']} {r['cell']} (tau_mean; inflation_mean/lo/hi)",
                     "source_point": y, "source_lo": lo, "source_hi": hi})
    for row, (seg, pt, x, y, lo, hi) in zip(prov[-len(sel):], drawn):
        (sx0, sx1), (sy0, sy1) = seg.get_xdata(), seg.get_ydata()
        px, py = pt.get_xdata()[0], pt.get_ydata()[0]
        ok = (px == x == sx0 == sx1 and py == y and sy0 == lo and sy1 == hi)
        row.update({"x_point": float(py), "x_lo": float(sy0), "x_hi": float(sy1), "y": float(px),
                    "readback_equal": ok, **st.colours_of(pt, seg)})
        if not ok:
            raise SystemExit(f"scatter readback mismatch {row['element']}")
    ax.cell_markers = [(f"{r['cohort']} {cell_label(r['cell'])}", d[1]) for r, d in zip(sel, drawn)]
    if panel == "a":
        if rings != ["DEAP valence DW|EEGNet"]:
            raise SystemExit(f"unexpected identity-dominated cells in panel a: {rings}")
        ax.set_xlabel("own-label effect $\\hat{\\tau}$ (pp, symlog)", labelpad=2)
        ax.set_ylabel("inflation (pp, symlog)", labelpad=1)
    return sel


def annotate_a(ax, rows):
    """Route labels placed next to their points (no leader lines that cross points or each other)."""
    hr = next(r for r in rows if r["cell"] == "HR|waveform|TSLR")
    hx, hlo = 100 * float(hr["tau_mean"]), 100 * float(hr["inflation_lo"])
    kw = dict(fontsize=FS["annotation"], color=C["ink"])
    out = [ax.text(0.42, 4.5, "HS-Stroke\nrow", ha="left", va="center", linespacing=1.0, **kw),
           ax.text(hx, 1.9, "HS-Stroke waveform", ha="center", va="center", **kw),
           ax.text(1.75, -0.75, "N2000", ha="left", va="center", **kw),
           ax.text(45.0, 26.0, "W500", ha="center", va="center", **kw),
           ax.text(40.0, 41.0, "DEAP EEGNet", ha="right", va="center", **kw)]
    # the HR waveform label is centred under the TS+LR waveform cell, below its interval; the TS+SVM waveform cell is
    # labelled in the zoom
    if not 1.9 < hlo - 0.4:
        raise SystemExit("HS-Stroke waveform label would touch its interval")
    return out


def main_figure(rows):
    NAME = "fig_recovery"
    W = 160.0
    rows_b = classical_rows() + network_rows(rows)
    if len(rows_b) != 29:
        raise SystemExit(f"panel b rows {len(rows_b)}")
    row_h, head_h = 3.35, 4.0
    n_groups = len({r["group"] for r in rows_b})
    top_margin, bottom_margin = 19.6, 12.0
    H = top_margin + n_groups * head_h + len(rows_b) * row_h + bottom_margin
    fig = st.figure(W, H)
    top = H - top_margin
    prov, strips = [], []
    ttl = H - 1.2
    # ---------------------------------------------------------------- panel a: scatter in the left column
    a_top, a_h = H - 8.0, 66.0
    ax_a = st.axes_mm(fig, 14.5, a_top - a_h, 46.0, a_h)
    scatter_panel(ax_a, rows, prov, NAME)
    annotate_a(ax_a, rows)
    x0z, x1z, y0z, y1z = ZOOM
    # the box marks the zoom window; each side is padded only as far as a zoomed marker (radius + half edge) reaches
    # past it, plus 0.4 pt (K2 review V-8; re-review R-2: a uniform pad clipped the W500 triangle, which is not zoomed).
    # The inset itself shows exactly the window. Asserted: every zoomed marker inside the box, every other marker
    # clear of it by >= 0.5 pt.
    px_pt = fig.dpi / 72.0
    (wx0, wy0), (wx1, wy1) = ax_a.transData.transform([(x0z, y0z), (x1z, y1z)])
    mk_a = [(lab, ax_a.transData.transform((a.get_xdata()[0], a.get_ydata()[0])),
             (a.get_markersize() + a.get_markeredgewidth()) / 2.0 * px_pt) for lab, a in ax_a.cell_markers]
    inside = [(c, r) for lab, c, r in mk_a if wx0 <= c[0] <= wx1 and wy0 <= c[1] <= wy1]
    outside = [(lab, c, r) for lab, c, r in mk_a if not (wx0 <= c[0] <= wx1 and wy0 <= c[1] <= wy1)]
    clear = 0.4 * px_pt
    p_l = max([r - (c[0] - wx0) for c, r in inside] + [0.0]) + clear
    p_r = max([r - (wx1 - c[0]) for c, r in inside] + [0.0]) + clear
    p_b = max([r - (c[1] - wy0) for c, r in inside] + [0.0]) + clear
    p_t = max([r - (wy1 - c[1]) for c, r in inside] + [0.0]) + clear
    bxp0, byp0, bxp1, byp1 = wx0 - p_l, wy0 - p_b, wx1 + p_r, wy1 + p_t
    for lab, c, r in outside:
        dx = max(bxp0 - c[0], 0.0, c[0] - bxp1)
        dy = max(byp0 - c[1], 0.0, c[1] - byp1)
        if math.hypot(dx, dy) < r + 0.5 * px_pt:
            raise SystemExit(f"zoom box touches a marker that is not in the zoom: {lab}")
    (bx0, by0), (bx1, by1) = ax_a.transData.inverted().transform([(bxp0, byp0), (bxp1, byp1)])
    ax_a.add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc="none", ec=C["ink_secondary"], lw=0.6,
                                 zorder=4))
    zx = ax_a.transData.inverted().transform(ax_a.transData.transform((bx0, 7.0)) - (3.0 * fig.dpi / 72.0, 0))[0]
    ax_a.text(zx, 7.0, "zoom", ha="right", va="center", fontsize=FS["annotation"], color=C["ink_secondary"])
    # zoom inset below the scatter (same values, log axes, no jitter); 49.5 x 30 mm (K2 review V-1)
    z_top, z_h = a_top - a_h - 15.5, 30.0
    ax_z = st.axes_mm(fig, 9.0, z_top - z_h, 49.5, z_h)
    sel = scatter_panel(ax_z, rows, prov, NAME, panel="a-zoom")
    for sp in ax_z.spines.values():
        sp.set_visible(True)
        sp.set_color(C["ink_secondary"])
        sp.set_linewidth(0.6)
    st.text_mm(fig, 9.0, z_top + 1.0, "zoom", va="bottom", ha="left", color=C["ink_secondary"])
    # zoom label placed from the data, 2 pt above the top of its interval (no leader line). Route labels 'DW' / 'W1000'
    # were removed after the re-review (V-6): the W1000 and DW cells interleave, so no label position is unambiguous;
    # R23C+ had no route label for this cluster either (cohort = shape and colour; routes in panel b and the tables)
    zkw = dict(fontsize=FS["annotation"], color=C["ink"], va="bottom")
    deap = [r for r in sel if r["cohort"].startswith("DEAP")]
    w1000 = [r for r in sel if r["cell"].startswith("W1000")]
    hsw = [r for r in sel if r["cohort"] == "HS-Stroke"]
    if len(deap) != 7 or len(hsw) != 1 or sorted(r["cohort"] for r in w1000) != ["Dreyer2023", "Dreyer2023",
                                                                                  "Lee2019", "Lee2019"]:
        raise SystemExit(f"zoom selection {len(sel)}: {len(deap)} DEAP, {len(w1000)} W1000, {len(hsw)} HS-Stroke")
    up_left = offset_copy(blended_transform_factory(ax_z.transAxes, ax_z.transData), fig=fig, x=0, y=2.0,
                          units="points")
    ax_z.text(0.03, 100 * float(hsw[0]["inflation_hi"]), "HS-Stroke\nwaveform", ha="left", linespacing=1.0,
              transform=up_left, **zkw)
    zoom_cells = {lab for lab, _ in ax_z.cell_markers}
    record_overlaps(NAME, "a", ax_a, ax_a.cell_markers, zoom_cells)
    record_overlaps(NAME, "a-zoom", ax_z, ax_z.cell_markers)
    # key of a (cohort, colour and stage), below the inset
    ky = z_top - z_h - 8.0
    items = [("Dreyer2023", True, "Dreyer2023 networks, prospective"),
             ("Lee2019", False, "Lee2019 networks, exploratory"),
             ("DEAP valence", True, "DEAP valence, prospective"), ("DEAP arousal", False, "DEAP arousal, secondary"),
             ("HS-Stroke", True, "HS-Stroke, prospective")]
    for i, (coh, prosp, txt) in enumerate(items):
        yy = ky - i * 3.3
        face, edge = cohort_colours(coh, prosp)
        ln = plt.Line2D([3.5 / W], [yy / H], marker=SHAPE[coh], ms=MK["size"] + (0.4 if "DEAP" in coh else 0),
                        mfc=face, mec=edge, mew=0.8, ls="none", transform=fig.transFigure)
        fig.add_artist(ln)
        st.legend_entry(NAME, f"cohort:{COHORT_KEY[coh]}" + ("" if prosp else ":tint"), txt, ln)
        st.text_mm(fig, 6.2, yy, txt, va="center")
    yy = ky - 5 * 3.3 - 1.0
    fig.add_artist(plt.Line2D([3.5 / W], [yy / H], marker="o", ms=MK["size"] + 3.0, mfc=DOM, mec=RING, mew=0.6,
                              ls="none", transform=fig.transFigure))
    st.legend_entry(NAME, "neutral:dominated", "most participants identity-dominated", face=DOM, edge=RING)
    st.text_mm(fig, 6.2, yy, "most participants identity-dominated", va="center")
    key_bottom = yy - 2.0
    if key_bottom < 0.5:
        raise SystemExit(f"left column overflows: key bottom {key_bottom:.1f} mm")
    # ---------------------------------------------------------------- panel b: right column
    x_lab, x_ax, w_ax, x_stat = 66.0, 102.5, 38.5, 145.0
    ax_b, drawn_b, glyphs = panel_b(fig, rows_b, x_lab, x_ax, w_ax, x_stat, top, row_h, head_h, prov, NAME, strips)
    OCCLUDERS.setdefault(id(ax_b), []).extend(pt for _, pt, _ in drawn_b)
    readback([p for p in prov if p["panel"] == "b" and p["series"] != "leaky"], drawn_b)
    record_intervals(NAME, "b", ax_b, [p for p in prov if p["panel"] == "b" and p["series"] != "leaky"], drawn_b)
    # ---------------------------------------------------------------- titles and keys
    st.panel_letter(fig, 1.0, ttl + 0.4, "a")
    st.text_mm(fig, 5.6, ttl, "Effect and inflation", fontsize=FS["panel_title"], fontweight="bold", va="top")
    st.panel_letter(fig, x_lab - 4.6, ttl + 0.4, "b")
    st.text_mm(fig, x_lab, ttl, "Recovery error", fontsize=FS["panel_title"], fontweight="bold", va="top")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    def x1_of(t):
        return t.get_window_extent(rend).x1 / fig.dpi / st.MM

    # estimator and leaky key: two rows under the title of b, left-aligned with it
    kx, ky2 = x_lab - 2.2, ttl - 5.6
    for est, txt in (("estar", "$E$*"), ("mix", "MIX")):
        sty = ESTIMATOR_STYLE[est]
        kl = ky2 + lane_dy(est)      # key repeats the lane geometry: interval just above (E*) / below (MIX)
        ln = plt.Line2D([(kx + 0.2) / W, (kx + 4.2) / W], [kl / H, kl / H], color=sty["line"], lw=CI_LW,
                        solid_capstyle="butt", transform=fig.transFigure)
        mk = plt.Line2D([(kx + 2.2) / W], [ky2 / H], marker=sty["marker"], ms=sty["ms"], mfc=sty["mfc"],
                        mec=sty["mec"], mew=sty["mew"], ls="none", transform=fig.transFigure)
        fig.add_artist(ln)
        fig.add_artist(mk)
        st.legend_entry(NAME, "estimator:" + ("E*" if est == "estar" else "MIX"), txt, mk, line=sty["line"])
        t = st.text_mm(fig, kx + 5.6, ky2, txt, va="center")
        kx = x1_of(t) + 4.0
    ky3 = ttl - 1.9 - 2 * 3.45      # re-review R-4: on the row of the third status-key entry ('excluded', short)
    kx = x_lab - 2.2
    tk = plt.Line2D([(kx + 2.2) / W], [ky3 / H], marker="|", ms=TICK_MS, color=LEAKY, mfc=LEAKY, mec=LEAKY, mew=1.1, ls="none",
                    transform=fig.transFigure)
    fig.add_artist(tk)
    st.legend_entry(NAME, "route_role:leaky", "leaky score − reference", tk)
    t = st.text_mm(fig, kx + 5.6, ky3, "leaky score − reference", va="center")
    kx = x1_of(t) + 4.0
    ar = plt.Line2D([(kx + 2.2) / W], [ky3 / H], marker=">", ms=MK["size"] - 2.2, color=LEAKY, mfc=LEAKY, mec=LEAKY,
                    ls="none", transform=fig.transFigure)
    fig.add_artist(ar)
    st.legend_entry(NAME, "route_role:leaky", "beyond axis", ar)
    t_beyond = st.text_mm(fig, kx + 5.6, ky3, "beyond axis", va="center")
    # status key directly above the status column (owner item V10): each glyph centred on the column's first glyph
    # position x_stat, its label right-aligned to the left of it (K2 review V-9)
    status_txt, key_glyphs = [], []
    for j, s_ in enumerate(GLYPH):
        yk = ttl - 1.9 - j * 3.45
        status_txt.append((s_, st.text_mm(fig, x_stat - 2.0, yk, s_, va="center", ha="right")))
        g = st.text_mm(fig, x_stat, yk, GLYPH[s_], va="center", ha="center", fontsize=FS["annotation"] + 1)
        g.set_gid(f"statuskey|{s_}")
        key_glyphs.append(g)
    fig.canvas.draw()
    x_first = status_txt[0][1].get_window_extent(rend).x0 / fig.dpi / st.MM
    t_status = st.text_mm(fig, x_first - 1.5, ttl - 1.9, "status", va="center", ha="right", style="italic",
                          color=C["ink_secondary"])
    fig.canvas.draw()
    est_key = [t for t in fig.texts if t.get_text() in ("$E$*", "MIX", "leaky score − reference", "beyond axis")]
    stat_key = [t for _, t in status_txt] + key_glyphs + [t_status]
    for a_ in est_key:
        for b_ in stat_key:
            if a_.get_window_extent(rend).overlaps(b_.get_window_extent(rend)):
                raise SystemExit(f"estimator key {a_.get_text()!r} overlaps status key {b_.get_text()!r}")
    if any(abs(g.get_position()[0] * W - x_stat) > 1e-9 for g in key_glyphs):
        raise SystemExit("status key glyphs are not on the status column")
    st.assert_fits(fig, [g for g in key_glyphs], W - 0.3, "status key")
    if ttl - 1.9 - 4 * 3.45 - 2.0 < top:
        raise SystemExit("status key runs into panel b")
    n_mix_new = sum(1 for p in prov if "NEW in R23C+" in p["quantity"])
    if n_mix_new != 4:
        raise SystemExit(f"new MIX elements drawn: {n_mix_new}")
    st.register_panels(NAME, {"a": (0, 0, x_lab - 6.0, H - key_bottom),
                              "a key": (0, H - key_bottom, x_lab - 6.0, H + 0.1),
                              "b": (x_lab - 6.0, 0, W + 0.1, H + 0.1)})
    rec = st.qa_record(fig, NAME)
    st.save(fig, NAME)
    st.write_plotted(NAME, prov)
    with open(os.path.join(st.DRAFT or os.path.join(st.RCC, "figures"), "STATUS_fig_recovery.tsv"), "w",
              encoding="utf-8") as fh:
        fh.write("group\trow\tstatus\tglyph\tidentity_dominated\n")
        for r, s_ in glyphs:
            fh.write(f"{r['group']}\t{r['label']}\t{s_}\t{GLYPH[s_]}\t{r['nd']}/{r['n']}\n")
    print(f"{NAME}: panel a {sum(p['panel'] == 'a' for p in prov)} cells (+{len(sel)} repeated in the zoom), panel b "
          f"{len(rows_b)} rows ({sum(p['panel'] == 'b' and p['series'] != 'leaky' for p in prov)} intervals, "
          f"{sum(p['series'] == 'leaky' for p in prov)} leaky ticks, {n_mix_new} R23C+ MIX); {len(strips)} cohort "
          f"strips; readback exact; {rec['width_mm']} x {rec['height_mm']:.1f} mm; font {rec['min_fontsize_pt']}-"
          f"{rec['max_fontsize_pt']} pt; {rec['n_text']} text objects")
    return strips


def inventory_rows():
    rows = st.tsv(SRC_EST)
    if len(rows) != 64:
        raise SystemExit("T_Estar_errors_all_cells must have 64 rows")
    cache, out = {}, []
    for r in rows:
        src, kp = r["source"], r["key_path"]
        j = cache.setdefault(src, st.jload(src))
        err = st.jget(j, kp)["error"]
        if err["mean"] != float(r["E_star_error_mean"]):
            raise SystemExit(f"inventory mean mismatch {src} {kp}")
        cellobj = st.jget(j, kp.rsplit("/", 1)[0])
        if "r18" in src:
            dom = bool(cellobj.get("excluded_as_identity_dominated"))
            sec = kp.split("/")[2]
            coh = "Lee2019" if "lee2019" in src else "Dreyer2023"
            grp = {"cells": f"{coh} classical, confirmatory",
                   "identity_dominated_reference_cells": f"{coh} classical, confirmatory",
                   "weak_leak_cells": f"{coh} weak-leak, confirmatory"}[sec]
        else:
            dom = bool(cellobj.get("identity_dominated_cell"))
            if "R19_A_dreyer" in src:
                grp = "Dreyer2023 networks, prospective"
            elif "R19_A_lee" in src:
                grp = "Lee2019 networks, exploratory" + (" all" if kp.startswith("/all/") else " subset")
            elif "valence" in src or "C2_deap" in src:
                grp = "DEAP valence, prospective"
            elif "arousal" in src:
                grp = "DEAP arousal, secondary"
            else:
                grp = "HS-Stroke, prospective"
        cell = kp.rsplit("/", 2)[-2]
        out.append({"group": grp, "label": cell_label(cell), "n": err["n"], "err": err, "dom": dom, "src": src,
                    "kp": kp, "cell": cell})
    return out


GROUP_ORDER = ["Lee2019 classical, confirmatory", "Dreyer2023 classical, confirmatory",
               "Lee2019 weak-leak, confirmatory", "Dreyer2023 weak-leak, confirmatory",
               "Dreyer2023 networks, prospective", "Lee2019 networks, exploratory all",
               "Lee2019 networks, exploratory subset", "DEAP valence, prospective", "DEAP arousal, secondary",
               "HS-Stroke, prospective"]


def inventory_figure(strips):
    NAME = "figS_estar_inventory"
    rows = inventory_rows()
    groups = []
    for g in GROUP_ORDER:
        rs = sorted([r for r in rows if r["group"] == g], key=lambda r: design_key(r["cell"]))
        ns = {r["n"] for r in rs}
        if len(ns) != 1:
            raise SystemExit(f"group {g} has more than one n: {ns}")
        n_ = ns.pop()
        if g.endswith(" all"):
            head = g[:-4] + f" (all {n_})"
        elif g.endswith(" subset"):
            if n_ != 40 or not all(r["kp"].startswith("/r18_confirmatory_40/") for r in rs):
                raise SystemExit("Lee2019 network subset is not the 40 confirmatory participants")
            head = g[:-7] + f" ({n_} of 54)"
        else:
            head = g + f" ({n_})"
        groups.append((head, rs))
    if sum(len(rs) for _, rs in groups) != 64:
        raise SystemExit("inventory grouping lost rows")
    for g, rs in groups:
        for r in rs:
            r["group"] = g
    left = [r for _, rs in groups[:4] for r in rs]
    right = [r for _, rs in groups[4:] for r in rs]
    row_h, head_h = 3.1, 4.0
    hl = 4 * head_h + len(left) * row_h
    hr = 6 * head_h + len(right) * row_h
    W = 160.0
    top_margin, bottom_margin = 8.5, 15.0
    H = top_margin + max(hl, hr) + bottom_margin
    fig = st.figure(W, H)
    top = H - top_margin
    prov, drawn, n_dom = [], [], 0
    for col, (rs_col, x_lab, x_ax, w_ax) in enumerate(((left, 2.2, 41.5, 35.5), (right, 82.2, 123.5, 35.5))):
        ypos, heads, spans, _ = layout_groups(rs_col, top, row_h, head_h)
        bottom = top - max(hl, hr)
        if spans[-1][1] > bottom:
            spans[-1] = (spans[-1][0], bottom)
        ax = error_axes(fig, x_ax, w_ax, bottom, top, spans, "$E$* − reference (pp)\n95% $t$ CI")
        head_txt = [st.text_mm(fig, x_lab, yy, g, va="center", ha="left", fontweight="bold") for g, yy in heads]
        lay = layout_groups(rs_col, top, row_h, head_h)
        cohort_strips(fig, lay[1], lay[2], x_lab - 1.9, head_h, NAME, strips)
        lab_txt = []
        for r, yy in ypos:
            lab_txt.append(st.text_mm(fig, x_lab + 2.0, yy, r["label"], va="center", ha="left"))
            if r["dom"]:
                ax.axhspan(yy - row_h / 2, yy + row_h / 2, color=DOM, lw=0, zorder=0)
                n_dom += 1
            m, lo, hi = 100 * r["err"]["mean"], 100 * r["err"]["lo"], 100 * r["err"]["hi"]
            if not (XLIM_B[0] < lo and hi < XLIM_B[1]):
                raise SystemExit(f"interval outside the axis: {r['label']}")
            sty = ESTIMATOR_STYLE["estar"]
            my = yy + GEO["figS2_marker_dy_mm"]
            ldy = lane_dy("estar")
            seg, = ax.plot([lo, hi], [my + ldy, my + ldy], color=ESTAR, lw=CI_LW, zorder=CI_Z, solid_capstyle="butt")
            pt, = ax.plot([m], [my], marker="o", ms=sty["ms"], mfc=ESTAR, mec=ESTAR, mew=sty["mew"],
                          ls="none", zorder=3)
            drawn.append((seg, pt, ldy))
            OCCLUDERS.setdefault(id(ax), []).append(pt)
            ROW_BOUNDS.append((NAME, "left" if col == 0 else "right", yy - row_h / 2, yy + row_h / 2, seg, pt))
            prov.append({"figure": NAME, "panel": "left" if col == 0 else "right", "element": f"{r['src']}{r['kp']}",
                         "series": "E*", "row_label": f"{r['group']} | {r['label']}",
                         "quantity": "E* error (pp), cohort mean, 95% t interval"
                                     + ("; identity-dominated cell (grey row)" if r["dom"] else ""), "marker": "o",
                         "filled": True, "identity_dominated_row": r["dom"], "transform": "x 100", "source": r["src"],
                         "semantic": "estimator:E*",
                         "source_sha256": st.sha256(r["src"]), "key_path": f"{r['kp']}/error (row of {SRC_EST})",
                         "source_point": m, "source_lo": lo, "source_hi": hi})
        st.assert_fits(fig, lab_txt, x_ax - 0.5, "row label")
        st.assert_fits(fig, head_txt, (x_ax + w_ax) if col else 80.0, "group heading")
    readback(prov, drawn)
    for p, d in zip(prov, drawn):
        record_intervals(NAME, p["panel"], d[1].axes, [p], [d])
    if n_dom != 9:
        raise SystemExit(f"identity-dominated cells {n_dom} != 9")
    for p, (seg, pt, _ldy) in zip(prov, drawn):
        if st.matplotlib.colors.to_hex(pt.get_markerfacecolor()) == "#ffffff":
            raise SystemExit(f"hollow marker in the inventory: {p['element']}")
    # one-line key: E*, identity-dominated row, cohort strips
    ky = H - 3.2
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    sty = ESTIMATOR_STYLE["estar"]
    kl = ky + lane_dy("estar")
    ln = plt.Line2D([0.6 / W, 4.4 / W], [kl / H, kl / H], color=ESTAR, lw=CI_LW, solid_capstyle="butt",
                    transform=fig.transFigure)
    mk = plt.Line2D([2.5 / W], [ky / H], marker="o", ms=sty["ms"], mfc=ESTAR, mec=ESTAR, mew=sty["mew"], ls="none",
                    transform=fig.transFigure)
    fig.add_artist(ln)
    fig.add_artist(mk)
    st.legend_entry(NAME, "estimator:E*", "$E$*", mk, line=ESTAR)
    st.text_mm(fig, 5.6, ky, "$E$*", va="center")
    fig.add_artist(plt.Rectangle((13.0 / W, (ky - 1.3) / H), 4.0 / W, 2.6 / H, color=DOM, lw=0,
                                 transform=fig.transFigure))
    st.legend_entry(NAME, "neutral:dominated", "identity-dominated cell", face=DOM)
    t = st.text_mm(fig, 18.2, ky, "identity-dominated cell", va="center")
    kx = t.get_window_extent(rend).x1 / fig.dpi / st.MM + 5.0
    st.text_mm(fig, kx, ky, "cohort", va="center", style="italic", color=C["ink_secondary"])
    kx += 10.5
    for coh in ("Lee2019", "Dreyer2023", "DEAP", "HS-Stroke"):
        p = plt.Rectangle((kx / W, (ky - 1.5) / H), 0.9 / W, 3.0 / H, facecolor=st.pal("cohort", coh), lw=0,
                          transform=fig.transFigure)
        fig.add_artist(p)
        st.legend_entry(NAME, f"cohort:{coh}", coh, p)
        t = st.text_mm(fig, kx + 1.8, ky, coh, va="center")
        kx = t.get_window_extent(rend).x1 / fig.dpi / st.MM + 3.6
    if kx > W:
        raise SystemExit("S2 key too wide")
    means = [p["source_point"] for p in prov]
    st.register_panels(NAME, {"left": (0, 0, 80.5, H + 0.1), "right": (80.5, 0, W + 0.1, H + 0.1)})
    rec = st.qa_record(fig, NAME)
    st.save(fig, NAME)
    st.write_plotted(NAME, prov)
    print(f"{NAME}: {len(prov)} E* rows with intervals; range {min(means):.4f} to {max(means):.4f} pp; {n_dom} "
          f"identity-dominated cells; {sum(s['figure'] == NAME for s in strips)} cohort strips; readback exact; "
          f"{rec['width_mm']} x {rec['height_mm']:.1f} mm; font {rec['min_fontsize_pt']}-{rec['max_fontsize_pt']} pt; "
          f"{rec['n_text']} text objects")


def main():
    rows = rec_rows()
    strips = main_figure(rows)
    inventory_figure(strips)
    check_lanes_in_rows()
    check_ticks_clear()
    write_qa_tables()
    write_fig4a_visibility()
    path = os.path.join(st.DRAFT or os.path.join(st.RCC, "figures"), "COHORT_STRIPS.tsv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("figure\tgroup\tcohort\tcolour\n")
        for s in strips:
            fh.write(f"{s['figure']}\t{s['group']}\t{s['cohort']}\t{s['colour']}\n")


if __name__ == "__main__":
    main()
