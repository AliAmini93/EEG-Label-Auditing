"""R23E: unchanged copy of R23D/scripts/r23d_fig_overview.py except the style import (r23e_style) and the environment
switch names (R23E_*). Figure content and geometry are unchanged unless stated in R23E/FIGURE_PROVENANCE.md.
"""
#!/usr/bin/env python3
"""R23D: copy of R23C_COLOR/scripts/r23cc_fig_overview.py with two text changes in panel c, the score label
(S -> A, notation item V9; the two design facts that quote the score follow the renamed main text) and the
assigned-label score drawn as mathtext $\\tilde{A}$ (was the Unicode glyph Ã in bold upright), so that A and its tilde
form read as one symbol, as in the text.

R23C++ K1: adapted from R23C_PLUS/scripts/r23cp_fig_overview.py (unchanged). Geometry, the 26 depicted facts,
the S-empty comparator, fixed / recomputed folds, the five property markers and the zero-prose rule are those of
R23C+. NEW (semantic colour, R23C_COLOR/figure_style.json):
  a  test windows dark blue (route_role/test_window), training windows light blue with an ink edge
     (route_role/train_window), shared samples ink hatching inside the training window; role tags: reference = slate
     italic (route_role/reference), leaky = dark grey upright (route_role/leaky); every other tag (comparator,
     label-free, guard, recomputed, schematic) upright grey, so italic means reference only (K2 review V-14); N2000 has
     no hatching (no shared sample).
  b, c  original label y = white token with a solid border; assigned label z = warm-grey token (route_role/
     assigned_label) with a dashed border; flipped units keep their audit colour (LD, IRL, PERM-F, PERM-RF) with the
     dashed border of an assigned label. Participant dots: route = ink, reference = slate.
  d  leaky = dark tick, reference = slate hexagon, E* = indigo disc, MIX = ochre diamond with a dark-ochre edge, the
     same colours and glyphs as Figure 4b and Supplementary Figure S2.

R23C+ docstring follows.

R23C+ CP1: Figure 1, study overview drawn from scratch as a visual schematic (manuscript \\label{fig:overview};
file figures/fig_overview). Replaces the R23C text-card overview (R23C_PLUS/before/fig_overview.*, d5454eb).

Schematic only: no data are plotted, no axis carries values; windows, tokens, flips, folds and participant dots are
illustrative. Every depicted design fact is traced to the manuscript in R23C_PLUS/figures/fig_overview_sources.json.
  a  routes: one 4-s trial cut into windows (G500/W500: 2-s windows at 0.5-s stride; G2000/N2000: two windows at 0 and
     2 s); fill = fold role of each window (test / training); hatching = samples shared by a training and a test window
     (W500 only); trial-grouped references keep every window of the trial in the test fold. Glyph table: what the
     selection/recentring routes read from the held-out set (test signals, test labels, the scored unit's own label);
     S-empty is marked as a comparator (dashed), not a reference.
  b  label interventions on 12 units in two recording runs: digits are assigned labels, filled = flipped. LD and IRL
     flip units independently (die; q = 0.05 or 0.5); PERM-F and PERM-RF share one within-run permutation (arcs join
     swapped units and never cross the run boundary, so class counts per run are kept). Fold band per row: fixed (same
     pattern as y) or recomputed (PERM-RF).
  c  refit k times -> held-out prediction -> scored against the original label y (S; RR, HTc) or the assigned label z
     (A-tilde; rho-hat, pi-hat); per participant, a one-sided t over the k values gives a flag; shares over participants
     on the route and on its reference (guard).
  d  scores: leaky score, reference score and the recovery estimates E*/MIX on an accuracy scale without values;
     brackets mark inflation (iv) and recovery error (v).
Property markers (i)-(v) are placed where each property is measured; the caption defines them.

Run from the repository root:
  "<fixed interpreter>" -I -B \
      publication/label_auditing_r23_20261209/R23C_COLOR/scripts/r23d_fig_overview.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r23e_style as st  # noqa: E402

st.setup()
plt = st.plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle, Polygon, Arc  # noqa: E402

C, M, FS, LW, MK = st.C, st.M, st.FS, st.LW, st.MK
NAME = "fig_overview"
INK, INK2 = C["ink"], C["ink_secondary"]
ZFILL = st.pal("route_role", "assigned_label")      # assigned label z (warm grey, dashed border)
YFILL = st.pal("route_role", "original_label")      # original label y (white, solid border)
TEST, TRAIN = st.pal("route_role", "test_window"), st.pal("route_role", "train_window")
HATCH = st.pal("route_role", "shared_hatch")
REF = st.pal("route_role", "reference")
LEAKY = st.pal("route_role", "leaky")
ESTAR, MIX_FACE, MIX_LINE = st.pal("estimator", "E*"), st.pal("estimator", "MIX"), st.pal("estimator", "MIX_line")
FOLD_SHADE = {f: st.pal("neutral", f"fold_{f}") for f in "ABCDE"}   # five folds (neutral greys, as R23C+)
FOLD_EDGE = st.pal("neutral", "fold_edge")
DASH = (0, (2.6, 1.1))                              # dashed border = assigned label
# Design facts drawn in the schematic and the manuscript phrase (main.tex) that states each; asserted on every run and
# written to R23D/figures/fig_overview_sources.json.
FACTS = [
    ("a: 2-s windows", "2-s windows were cut after the cue"),
    ("a: G500/W500, five windows at 0.5-s stride", "five windows per trial (stride 0.5\\,s, 75\\,\\% overlap)"),
    ("a: W500 hatching, shared samples", "sibling windows share samples"),
    ("a: G2000/N2000, two windows at 0 and 2 s", "two windows per trial at 0 and 2\\,s"),
    ("a: N2000 no hatching", "no shared sample (weak route)"),
    ("a: trial-grouped references, folds over trials", "folds over trials vs over windows"),
    ("a: Sin selects inside each training fold (reads no held-out data)", "inside each training fold"),
    ("a: Sout reads test labels (selection on all trials)", "once on all trials (TS+LR)"),
    ("a: S reads the test labels incl. the unit's own", "reported epoch chosen per fold by test accuracy (S)"),
    ("a: S-empty reads other held-out labels only", "on the fold's other held-out trials (\\Sempty)"),
    ("a: S-empty is a comparator, not a reference", "\\Sempty{} is not a trial-grouped reference"),
    ("a: recentring reads unlabelled test signals only", "recentring with unlabelled test signals"),
    ("b: five folds, stratified by class and run", "folds were five-fold, stratified by class and recording run"),
    ("b: LD independent flips q = 0.05, fixed folds", "independent flips with $q=0.05$, fixed folds"),
    ("b: IRL independent flips q = 0.5, fixed folds", "independent flips with $q=0.5$, fixed folds"),
    ("b: PERM-F within-run permutation, counts kept, fixed folds",
     "labels permuted uniformly within each recording run (class counts kept), fixed folds"),
    ("b: PERM-RF same draws, folds recomputed", "the same permutation draws with folds recomputed on the permuted labels"),
    ("c: RR from A (original label), LD", "per-refit ratio contrast $\\mathrm{RR}_r$ (mean $A$ over the unflipped minus the flipped units"),
    ("c: rho-hat from A-tilde (assigned label), IRL", "per-refit $\\hat\\rho_r=2(\\bar{\\tilde A}_r-\\tfrac12)$"),
    ("c: pi-hat from A-tilde, PERM", "$\\hat\\pi_r=2(\\bar{\\tilde A}_r-\\tfrac12)$"),
    ("c: HTc from A", "$\\mathrm{HTc}_r=N^{-1}\\sum_i (A_{ir}-c_i)\\,w_{ir}$"),
    ("c: HTc for LD and IRL", "we also scored LD and IRL with HTc"),
    ("c: one-sided t over k values -> flag", "$D_p\\gets[\\text{status}=\\text{ok}\\wedge P<\\alpha]$"),
    ("c: guard on the reference", "failed $\\gets[\\mathrm{CP}_{\\mathrm{lower}}(f,n_a)>\\alpha]\\vee[0\\notin t\\text{-}\\mathrm{CI}_{95}(M_p)]$"),
    ("d: (iv) inflation = leaky - reference", "the leaky score minus the score of one specified reference pipeline"),
    ("d: (v) recovery error of the reference estimator", "the error of an estimator of that reference score"),
]


def check_facts():
    with open(os.path.join(st.MAN, "main.tex"), encoding="utf-8") as fh:
        tex = fh.read()
    out = []
    for what, phrase in FACTS:
        n = tex.count(phrase)
        if n == 0:
            raise SystemExit(f"schematic fact not stated in main.tex: {what!r}: {phrase!r}")
        line = tex[:tex.index(phrase)].count("\n") + 1
        out.append({"depicted": what, "manuscript_phrase": phrase, "main_tex_line": line, "occurrences": n})
    path = os.path.join(st.DRAFT or os.path.join(st.RCP, "figures"), "fig_overview_sources.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"figure": "fig_overview", "kind": "schematic; no data plotted", "facts": out,
                   "token_text_contrast_wcag": {k: {"text": v[0], "ratio": v[1]} for k, v in TOKEN_CONTRAST.items()}},
                  fh, indent=1, ensure_ascii=False)
    return len(out)
W, H = 160.0, 112.2     # R23C++ K2 (re-review R-1): +1.2 mm for the V-16 key move, so panel d stays inside
T8, T9 = FS["annotation"], FS["panel_title"]


def T(ax, x, y, s, size=T8, **kw):
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    return ax.text(x, y, s, fontsize=size, **kw)


def rect(ax, x, y, w, h, fc, ec=INK, lw=0.6, **kw):
    p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, **kw)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, lw=0.8, color=INK, style="-|>", ms=6, **kw):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0, **kw)
    ax.add_patch(a)
    return a


def roman(ax, x, y, r):
    """Circled property marker (i)-(v); 8-pt numeral in a 2.4-mm circle."""
    ax.add_patch(Circle((x, y), 2.35, fc="white", ec=INK, lw=0.7, zorder=6))
    return T(ax, x, y - 0.1, r, ha="center", zorder=7, fontweight="bold")


TOKEN_CONTRAST = {}
TOKEN_KIND = []


def _lum(hexcol):
    """WCAG 2.x relative luminance of an sRGB colour."""
    rgb = [int(hexcol.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def token(ax, x, y, s, digit, fill, assigned=False):
    """Label token; the digit takes ink or white, whichever contrasts more with the fill (WCAG >= 4.5 asserted).
    Original label: solid border; assigned label: dashed border (non-colour cue)."""
    fill_hex = "#FFFFFF" if fill == "white" else st.matplotlib.colors.to_hex(fill).upper()
    ink_hex = st.matplotlib.colors.to_hex(INK).upper()
    txt = max((ink_hex, "#FFFFFF"), key=lambda c: _contrast(fill_hex, c))
    ratio = _contrast(fill_hex, txt)
    if ratio < 4.5:
        raise SystemExit(f"token text contrast {ratio:.2f} < 4.5 on {fill_hex}")
    TOKEN_CONTRAST[fill_hex] = (txt, round(ratio, 2))
    rect(ax, x, y, s, s, fill, ec=INK, lw=0.6 if assigned else 0.5, ls=DASH if assigned else "-")
    TOKEN_KIND.append("assigned" if assigned else "original")
    return T(ax, x + s / 2, y + s / 2 - 0.05, str(digit), ha="center", color=txt)


def die(ax, x, y, s=3.6):
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=INK, lw=0.6))
    for dx, dy in ((0.27, 0.27), (0.73, 0.73), (0.5, 0.5), (0.27, 0.73), (0.73, 0.27)):
        ax.add_patch(Circle((x + dx * s, y + dy * s), 0.28, fc=INK, ec="none"))


def flag(ax, x, y, h=4.2, filled=True):
    ax.plot([x, x], [y, y + h], color=INK, lw=0.7)
    ax.add_patch(Polygon([(x, y + h), (x + 2.4, y + h - 0.9), (x, y + h - 1.8)], fc=INK if filled else "white",
                         ec=INK, lw=0.6))


def fold_band(ax, x, y, pattern, cw=1.05, h=2.2):
    for j, f in enumerate(pattern):
        xx = x + j * cw + (0.6 if j >= 6 else 0)
        rect(ax, xx, y, cw, h, FOLD_SHADE[f], ec=FOLD_EDGE, lw=0.3)


def main():
    fig = st.figure(W, H)
    ax = st.canvas(fig)
    texts = []

    # ===================================================================== panel a: routes
    st.panel_letter(fig, 0.8, H - 0.6, "a")
    T(ax, 5.6, H - 3.0, "Routes", T9, fontweight="bold")
    x0, sec = 17.0, 8.0                      # trial time axis: 0-4 s -> x0 .. x0 + 32 mm
    yt = H - 9.0
    for s_ in (0, 2, 4):
        T(ax, x0 + s_ * sec, yt, f"{s_} s" if s_ == 4 else str(s_), ha="center", color=INK2)
        ax.plot([x0 + s_ * sec] * 2, [yt - 2.2, yt - 1.6], color=INK2, lw=0.5)
    rows = [("G500", "reference", [(0.0, "test"), (0.5, "test"), (1.0, "test"), (1.5, "test"), (2.0, "test")]),
            ("W500", "leaky", [(0.0, "train"), (0.5, "test"), (1.0, "train"), (1.5, "train"), (2.0, "test")]),
            ("G2000", "reference", [(0.0, "test"), (2.0, "test")]),
            ("N2000", "leaky", [(0.0, "test"), (2.0, "train")])]
    y = yt - 3.4
    row_y = {}
    n_hatched = 0
    for code, role, wins in rows:
        if code == "G2000":
            y -= 2.6
        te = [(on, on + 2) for on, r in wins if r == "test"]
        stacked = len(wins) == 5
        bh, gap_ = (0.95, 0.28) if stacked else (2.4, 0.0)
        top = y
        for j, (on, role_w) in enumerate(wins):
            yy = top - (j + 1) * bh - j * gap_ if stacked else top - bh
            rect(ax, x0 + on * sec, yy, 2.0 * sec, bh, TEST if role_w == "test" else TRAIN, lw=0.45)
            if role_w == "train":
                # hatch, inside the training window itself, the samples that a test window also contains
                segs = sorted((max(on, b0), min(on + 2, b1)) for b0, b1 in te if min(on + 2, b1) > max(on, b0))
                if segs:
                    lo, hi = segs[0][0], max(e for _, e in segs)
                    rect(ax, x0 + lo * sec, yy, (hi - lo) * sec, bh, "none", ec=HATCH, lw=0.45, hatch="//////")
                    n_hatched += 1
        bottom = top - 5 * bh - 4 * gap_ if stacked else top - bh
        texts.append(T(ax, 0.8, (top + bottom) / 2, code, fontweight="bold"))
        texts.append(T(ax, x0 + 4 * sec + 2.0, (top + bottom) / 2, role, color=REF if role == "reference" else LEAKY,
                       style="italic" if role == "reference" else "normal"))
        row_y[code] = ((top + bottom) / 2, top, bottom)
        y = bottom - 2.2
    if n_hatched != 3:
        raise SystemExit(f"expected the three W500 training windows to share samples, got {n_hatched}")
    # pair brackets: reference / leaky pairs
    for a_, b_ in (("G500", "W500"), ("G2000", "N2000")):
        ya, yb = row_y[a_][1] + 0.3, row_y[b_][2] - 0.3
        ax.plot([x0 - 2.2] * 2, [yb, ya], color=st.pal("neutral", "pair_bracket"), lw=0.5)
    roman(ax, 66.4, (row_y["W500"][2] + row_y["G2000"][1]) / 2, "ii")
    # legend of the window diagram
    ly = y - 1.6       # R23C++ K2 (V-16): key kept clear of the N2000 training window (N2000 shares no sample)
    st.legend_entry(NAME, "route_role:train_window", "train", rect(ax, x0, ly - 1.1, 3.2, 2.2, TRAIN, lw=0.45))
    T(ax, x0 + 4.2, ly, "train")
    st.legend_entry(NAME, "route_role:test_window", "test", rect(ax, x0 + 13.0, ly - 1.1, 3.2, 2.2, TEST, lw=0.45))
    T(ax, x0 + 17.2, ly, "test")
    rect(ax, x0 + 25.0, ly - 1.1, 3.2, 2.2, TRAIN, lw=0.45)
    st.legend_entry(NAME, "route_role:shared_hatch", "shared samples",
                    rect(ax, x0 + 25.0, ly - 1.1, 3.2, 2.2, "none", ec=HATCH, lw=0.45, hatch="//////"))
    T(ax, x0 + 29.2, ly, "shared samples")
    # glyph table: what each selection / recentring route reads from the held-out set, in reference-leaky pairs
    gy = ly - 6.4
    cols = [("test\nsignals", 34.0), ("test\nlabels", 47.5), ("own\nlabel", 60.5)]
    for lab, cx in cols:
        T(ax, cx, gy + 0.6, lab, ha="center", color=INK2, linespacing=1.05)
    routes = [("Sin", (0, 0, 0), "reference"), ("Sout", (1, 1, 1), "leaky"), None,
              ("S∅", (1, 1, 0), "comparator"), ("S", (1, 1, 1), "leaky"), None,
              ("recentring", (1, 0, 0), "label-free")]
    yy = gy - 5.2
    tab_y = {}
    for item in routes:
        if item is None:
            yy -= 1.4
            continue
        code, use, tag = item
        texts.append(T(ax, 0.8, yy, code, fontweight="bold"))
        # R23C++ K2 (V-14): italic slate is reserved for the reference role; comparator / label-free are upright grey
        T(ax, 17.0 if code == "recentring" else 9.4, yy, tag, style="italic" if tag == "reference" else "normal",
          color={"leaky": LEAKY, "reference": REF}.get(tag, INK2))
        for (lab, cx), u in zip(cols, use):
            ax.plot([cx], [yy], marker="o", ms=4.6, mfc=INK if u else "white", mec=INK, mew=0.8, ls="none")
        if code == "S∅":
            ax.add_patch(FancyBboxPatch((0.2, yy - 1.8), 62.6, 3.6, boxstyle="round,pad=0,rounding_size=0.8",
                                        fc="none", ec=INK2, lw=0.6, ls=(0, (2.0, 1.4))))
        tab_y[code] = yy
        yy -= 3.9
    roman(ax, 66.4, (tab_y["Sout"] + tab_y["S∅"]) / 2, "ii")
    a_bottom = tab_y["recentring"] - 3.6

    # ===================================================================== panel b: label interventions
    bx = 70.0
    st.panel_letter(fig, bx - 0.6, H - 0.6, "b")
    T(ax, bx + 4.2, H - 3.0, "Label interventions", T9, fontweight="bold")
    T(ax, W - 0.6, H - 3.0, "schematic", ha="right", color=INK2)
    ts, tg, rg = 3.55, 0.45, 2.4                      # token size, gap, run gap
    tx0 = bx + 19.0
    def tx(j):
        return tx0 + j * (ts + tg) + (rg if j >= 6 else 0)
    y_lab = [0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1]        # original labels, 3 + 3 per run
    flips = {
        "LD": [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        "IRL": [1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1],
        "PERM-F": [1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1],
        "PERM-RF": [1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1],
    }
    swaps = [(0, 1), (3, 4), (8, 11)]                  # within-run swaps (each pairs a 0 and a 1)
    for a_, b_ in swaps:
        if (a_ < 6) != (b_ < 6) or y_lab[a_] == y_lab[b_]:
            raise SystemExit("schematic permutation must swap a 0 and a 1 within one run")
    for code in ("PERM-F", "PERM-RF"):
        if sorted(j for s in swaps for j in s) != [j for j, f in enumerate(flips[code]) if f]:
            raise SystemExit("permutation flips must equal the swapped units")
    folds0 = list("ABCDEA" "BCDEAE")
    folds_rf = list("DAEBCB" "ECADBA")
    if folds_rf == folds0 or sorted(set(folds0)) != list("ABCDE") or sorted(set(folds_rf)) != list("ABCDE"):
        raise SystemExit("fold strips must use all five folds and differ for PERM-RF")
    fbx = tx(11) + ts + 1.6
    yb = H - 11.2
    T(ax, (tx(0) + tx(5) + ts) / 2, yb + 1.6, "run 1", ha="center", color=INK2)
    T(ax, (tx(6) + tx(11) + ts) / 2, yb + 1.6, "run 2", ha="center", color=INK2)
    rows_b = [("y", None), ("LD", "0.05"), ("IRL", "0.5"), ("PERM-F", None), ("PERM-RF", None)]
    ry = {}
    yy = yb - 1.6 - ts
    for code, q in rows_b:
        if code == "PERM-F":
            yy -= 2.2                                   # room for the swap arcs
        ry[code] = yy
        col = C.get(code, INK)
        fl = flips.get(code, [0] * 12)
        for j in range(12):
            z = y_lab[j] ^ fl[j]
            token(ax, tx(j), yy, ts, z, (col if fl[j] else ZFILL) if code != "y" else YFILL, assigned=code != "y")
        if code == "y":
            texts.append(T(ax, bx + 1.0, yy + ts / 2, "y", style="italic", fontweight="bold"))
        else:
            km, = ax.plot([bx + 2.2], [yy + ts / 2], marker=M[code], ms=MK["size"], color=col, ls="none")
            st.legend_entry(NAME, f"audit:{code}", code, km)
            texts.append(T(ax, bx + 4.4, yy + ts / 2, code, fontweight="bold", color=INK))
        if q:
            die(ax, tx(0) - 5.0, yy - 0.02, s=3.6)
            T(ax, bx + 4.4, yy - 2.6, f"$q$ = {q}", color=INK2)
        if code.startswith("PERM"):
            for a_, b_ in swaps:
                cx = (tx(a_) + tx(b_) + ts) / 2
                wdt = tx(b_) - tx(a_)
                ax.add_patch(Arc((cx, yy + ts + 0.2), wdt, 3.2 if wdt < 6 else 4.4, theta1=0, theta2=180, lw=0.7,
                                 color=col))   # audit colour, as R23C+
        pat = folds_rf if code == "PERM-RF" else folds0
        for j in range(12):                     # fold of each unit: a strip directly under its token
            rect(ax, tx(j), yy - 1.35, ts, 0.95, FOLD_SHADE[pat[j]], ec=FOLD_EDGE, lw=0.3)
        if code == "y":
            T(ax, fbx, yy - 0.9, "folds", color=INK2)
        yy -= ts + 4.9
    # run divider
    xd = (tx(5) + ts + tx(6)) / 2
    ax.plot([xd, xd], [ry["PERM-RF"] - 1.0, yb + 0.6], color=st.pal("neutral", "run_divider"), lw=0.6,
            ls=(0, (1.5, 1.2)))
    # fold-band annotations: recomputed only for PERM-RF
    T(ax, fbx, ry["PERM-RF"] - 0.9, "recomputed", color=INK2)
    b_bottom = ry["PERM-RF"] - 4.4

    # ===================================================================== panel c: refit, score, decide
    cy_top = min(a_bottom, b_bottom) - 1.0
    st.panel_letter(fig, 0.8, cy_top + 0.4, "c")
    T(ax, 5.6, cy_top - 2.0, "Refit, score, decide", T9, fontweight="bold")
    mid = cy_top - 22.0                 # vertical centre line of the chain
    # input: assigned labels from b, folds
    zx = 6.0
    token(ax, zx, mid + 9.0, 4.2, "z", ZFILL, assigned=True)
    T(ax, zx + 5.6, mid + 11.1, "assigned", color=INK2)
    arrow(ax, (zx + 2.1, mid + 8.8), (zx + 2.1, mid + 4.4))
    # refit box with loop
    ax.add_patch(FancyBboxPatch((2.0, mid - 4.2), 18.0, 8.4, boxstyle="round,pad=0,rounding_size=1.2", fc="white",
                                ec=INK, lw=0.8))
    T(ax, 11.0, mid, "refit", ha="center", fontweight="bold")
    ax.add_patch(Arc((11.0, mid - 4.2), 10.0, 5.0, theta1=200, theta2=340, lw=0.7, color=INK))
    arrow(ax, (14.9, mid - 6.15), (15.9, mid - 5.6), lw=0.7, ms=5)
    T(ax, 11.0, mid - 9.4, "× $k$", ha="center")
    # prediction token
    px = 27.0
    arrow(ax, (20.2, mid), (px - 0.4, mid))
    token(ax, px, mid - 2.3, 4.6, "ŷ", "white")
    roman(ax, 23.6, mid + 4.4, "i")
    # two scoring branches
    up, lo = mid + 8.0, mid - 8.0
    for yv, ref_tok, ref_fill, score, stats in (
            (up, "y", YFILL, "$A$", [("RR", ["LD"]), ("HTc", ["LD", "IRL"])]),   # R23D: score renamed S -> A (V9)
            (lo, "z", ZFILL, "$\\tilde{A}$", [("$\\hat{\\rho}$", ["IRL"]), ("$\\hat{\\pi}$", ["PERM-F", "PERM-RF"])])):
        arrow(ax, (px + 4.8, mid + (1.4 if yv > mid else -1.4)), (38.6, yv), lw=0.7)
        T(ax, 39.2, yv, "vs", color=INK2)
        token(ax, 43.4, yv - 2.1, 4.2, ref_tok, ref_fill, assigned=ref_tok == "z")
        arrow(ax, (48.2, yv), (53.4, yv), lw=0.7)
        T(ax, 54.0, yv, score, fontweight="bold")
        arrow(ax, (58.6, yv), (62.4, yv), lw=0.7)
        sx = 63.4
        for lab, auds in stats:
            t = T(ax, sx, yv, lab)
            fig.canvas.draw()
            bb = t.get_window_extent(fig.canvas.get_renderer())
            sx = bb.x1 / fig.dpi * 25.4 + 1.2
            for a_ in auds:
                ax.plot([sx + 1.1], [yv], marker=M[a_], ms=MK["size"] - 0.4, color=C[a_], ls="none")
                sx += 2.9
            sx += 2.0
    # converge to per-participant decision
    dx = 89.0
    for yv in (up, lo):
        arrow(ax, (dx - 4.4, yv), (dx + 0.2, mid + (1.6 if yv > mid else -1.6)), lw=0.7)
    ax.add_patch(FancyBboxPatch((dx + 0.4, mid - 3.0), 8.0, 6.0, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="white", ec=INK, lw=0.7))
    T(ax, dx + 4.4, mid, "$t$", ha="center")
    T(ax, dx + 4.4, mid - 5.6, "$k$ values", ha="center", color=INK2)
    arrow(ax, (dx + 8.6, mid), (dx + 12.2, mid), lw=0.7)
    flag(ax, dx + 13.2, mid - 2.4)
    # shares over participants: route and reference
    sx0 = 107.0
    for yv, lab in ((mid + 5.0, "route"), (mid - 5.0, "reference")):
        T(ax, sx0 + 3.0, yv + 3.3, lab, color=INK if lab == "route" else REF,
          style="normal" if lab == "route" else "italic")
        pat = [1, 0, 1, 1, 0, 0, 1, 0] if lab == "route" else [0, 0, 0, 1, 0, 0, 0, 0]
        for j, f in enumerate(pat):
            dc = INK if lab == "route" else REF
            ax.plot([sx0 + 0.9 + j * 2.35], [yv], marker="o", ms=3.4, mfc=dc if f else "white", mec=dc, mew=0.6,
                    ls="none")
    arrow(ax, (dx + 16.4, mid + 1.0), (sx0 - 0.6, mid + 4.4), lw=0.6)
    arrow(ax, (dx + 16.4, mid - 1.0), (sx0 - 0.6, mid - 4.4), lw=0.6)
    T(ax, sx0 + 3.0, mid - 8.6, "guard", color=INK2)
    roman(ax, sx0 + 21.6, mid + 5.0, "iii")
    c_right = sx0 + 26.0

    # ===================================================================== panel d: scores
    dx0 = 137.0
    st.panel_letter(fig, dx0 - 4.4, cy_top + 0.4, "d")
    T(ax, dx0, cy_top - 2.0, "Scores", T9, fontweight="bold")
    axx = dx0 - 2.0
    ybot, ytop = mid - 13.0, mid + 14.0
    if ybot < 0.6:
        raise SystemExit(f"panel d axis runs off the figure bottom (ybot {ybot:.2f} mm)")
    arrow(ax, (axx, ybot), (axx, ytop), lw=0.7, ms=5)
    T(ax, axx + 1.4, ytop - 0.6, "accuracy", color=INK2)
    # the same glyphs and colours as Figure 4b / S2: leaky = dark tick, E* = indigo disc, MIX = ochre diamond with a
    # dark-ochre edge; reference = slate hexagon
    lv = {"leaky": mid + 8.0, "reference": mid - 0.5, "E*": mid - 6.0, "MIX": mid - 10.0}
    g = {}
    g["leaky"], = ax.plot([axx + 3.0], [lv["leaky"]], marker="_", ms=6.0, mew=1.4, color=LEAKY, ls="none")
    g["reference"], = ax.plot([axx + 3.0], [lv["reference"]], marker=M["reference"], ms=5.0, color=REF, ls="none")
    # R23C++ K2 (V-19): marker sizes identical to Figure 4b / S2 (MK size - 0.4 disc, MK size - 1.0 diamond)
    g["E*"], = ax.plot([axx + 3.0], [lv["E*"]], marker="o", ms=MK["size"] - 0.4, mfc=ESTAR, mec=ESTAR, mew=0.8,
                       ls="none")
    g["MIX"], = ax.plot([axx + 3.0], [lv["MIX"]], marker="D", ms=MK["size"] - 1.0, mfc=MIX_FACE, mec=MIX_LINE,
                        mew=0.9, ls="none")
    for k_, sem in (("leaky", "route_role:leaky"), ("reference", "route_role:reference"), ("E*", "estimator:E*"),
                    ("MIX", "estimator:MIX")):
        st.legend_entry(NAME, sem, k_, g[k_])
    for k_, v in lv.items():
        T(ax, axx + 5.4, v, {"E*": "$E$*"}.get(k_, k_), color={"reference": REF, "leaky": LEAKY}.get(k_, INK),
          style="italic" if k_ == "reference" else "normal")
    # brackets
    xb = W - 2.6
    for ya, yb_ in ((lv["reference"], lv["leaky"]), (lv["MIX"], lv["reference"])):
        ax.plot([xb - 1.0, xb, xb, xb - 1.0], [ya + 0.4, ya + 0.4, yb_ - 0.4, yb_ - 0.4], color=INK, lw=0.6)
    roman(ax, xb, (lv["reference"] + lv["leaky"]) / 2, "iv")
    roman(ax, xb, (lv["MIX"] + lv["reference"]) / 2, "v")

    # ===================================================================== panel boxes, QA, save
    st.register_panels(NAME, {"a": (0, 0, 68.5, H - cy_top - 1.0), "b": (68.5, 0, W + 0.1, H - cy_top - 1.0),
                              "c": (0, H - cy_top - 1.0, dx0 - 5.0, H + 0.1),
                              "d": (dx0 - 5.0, H - cy_top - 1.0, W + 0.1, H + 0.1)})
    rec = st.qa_record(fig, NAME)
    st.save(fig, NAME)
    n_facts = check_facts()
    # solid: 12 y tokens (b), y in c, prediction ŷ (c); dashed: 4 x 12 assigned tokens (b), z input and z branch (c)
    if TOKEN_KIND.count("original") != 12 + 1 + 1 or TOKEN_KIND.count("assigned") != 48 + 2:
        raise SystemExit(f"token kinds {TOKEN_KIND.count('original')} original / {TOKEN_KIND.count('assigned')} assigned")
    print(f"{NAME}: schematic; {n_facts} depicted facts matched to main.tex; {rec['n_text']} text objects; {rec['width_mm']} x {rec['height_mm']} mm; "
          f"font {rec['min_fontsize_pt']}-{rec['max_fontsize_pt']} pt")


if __name__ == "__main__":
    main()
