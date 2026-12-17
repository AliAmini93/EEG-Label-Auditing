"""R23E shared figure style: path-adapted copy of R23D/scripts/r23d_style.py.

Differences: configuration from R23E/figure_style.json (v3.2.0 = v3.1.0 with neutral export metadata, item C9);
records go to R23E/; scratch-preview switch R23E_DRAFT. The R23D docstring follows.

R23D shared figure style.

Path-adapted copy of R23C_COLOR/scripts/r23cc_style.py (unchanged in R23C_COLOR). Differences:
  * configuration from R23D/figure_style.json (v3.1.0 = v3.0.0 palettes plus the interval-lane geometry of C5);
    receipts, panel boxes, legend entries and plotted-data ledgers go to R23D/ (never to R23C_COLOR/ or an earlier
    phase folder); the scratch-preview switch is R23D_DRAFT;
  * seg_point_offset(): read-back of an interval drawn in its own lane (y differs from the marker by a fixed offset).
The R23C++ docstring follows.

R23C++ shared figure style (semantic colour refinement).
Path-adapted copy of R23C_PLUS/scripts/r23cp_style.py (unchanged; it still documents R23C+). Differences:
  * configuration from R23C_COLOR/figure_style.json (v3.0.0: semantic palettes); receipts, panel boxes, legend
    entries and plotted-data ledgers go to R23C_COLOR/ (never to R23C_PLUS/ or an earlier phase folder);
  * PDF/SVG/PNG metadata: 'R23C++' for the recoloured figures; the two figures kept unchanged (Figure 3, S1) are
    rendered with the R23C+ metadata so that their bytes can be compared with the R23C+ files;
  * the plotted-data ledger gains colour columns read back from the drawn artists (face, edge, line) and the
    semantic key of the colour; legend entries are recorded from their artists (qa/legend_entries.json);
  * palette helpers (pal, tint) and the WCAG contrast function.
It registers FreeSans files that are already on the system (no installation) and draws nothing itself.
"""
import csv
import hashlib
import json
import os
import string

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends import backend_pdf  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ROOT = os.getcwd()
PKG = os.path.join(ROOT, "publication", "label_auditing_r23_20261209")
RCC = os.path.join(PKG, "R23E")
RCP = RCC           # alias: code copied from R23C+/R23C++ writes its records under R23D/
MAN = os.path.join(PKG, "manuscript")
FIGDIR = os.path.join(MAN, "figures")
REL = "publication/label_auditing_r23_20261209/"
with open(os.path.join(RCC, "figure_style.json"), encoding="utf-8") as _fh:
    CFG = json.load(_fh)

C = CFG["colours"]
M = CFG["markers"]
FS = CFG["font"]["sizes_pt"]
LW = CFG["lines_pt"]
MK = CFG["markers_pt"]
MM = 1 / 25.4
DRAFT = os.environ.get("R23E_DRAFT", "")   # scratch directory: previews only, nothing written in the repository
_PDF_TAG = {"name": "r23cp"}


def pal(domain, key, field="hex"):
    """Colour of one semantic palette entry (figure_style.json 'palettes')."""
    return CFG["palettes"][domain]["entries"][key][field]


def hexkey(h):
    """Upper-case #RRGGBB of any matplotlib colour."""
    return matplotlib.colors.to_hex(h).upper()


def _lum(hexcol):
    rgb = [int(hexcol.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a, b="#FFFFFF"):
    """WCAG 2.x contrast ratio of two sRGB colours."""
    la, lb = sorted((_lum(hexkey(a)), _lum(hexkey(b))), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _subset_psname(self, ps_name, charmap):
    """Distinct font-subset tag per figure (PDF 32000-1, 9.6.4); see R23C/scripts/r23c_style.py for the defect."""
    d = hashlib.sha256(f"{_PDF_TAG['name']}|{ps_name}".encode()).digest()
    return "".join(string.ascii_uppercase[b % 26] for b in d[:6]) + "+" + ps_name


def setup():
    backend_pdf.PdfFile._get_subsetted_psname = _subset_psname
    for path in CFG["font"]["files"].values():
        if not os.path.exists(path):
            raise SystemExit(f"font file missing: {path}")
        font_manager.fontManager.addfont(path)
    fam = CFG["font"]["family"]
    plt.rcParams.update({
        "font.family": fam, "font.size": FS["tick"],
        "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic",
        "mathtext.bf": f"{fam}:bold", "mathtext.sf": fam, "mathtext.default": "it",
        "axes.labelsize": FS["axis_label"], "axes.titlesize": FS["panel_title"],
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "legend.fontsize": FS["legend"],
        "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"], "text.color": C["ink"],
        "xtick.color": C["ink"], "ytick.color": C["ink"], "axes.linewidth": LW["axes"],
        "xtick.major.width": LW["tick_width"], "ytick.major.width": LW["tick_width"],
        "xtick.major.size": LW["tick_length"], "ytick.major.size": LW["tick_length"],
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "axes.unicode_minus": True, "pdf.fonttype": CFG["font"]["pdf_fonttype"], "ps.fonttype": 42,
        "svg.fonttype": CFG["font"]["svg_fonttype"], "svg.hashsalt": "r23cp",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "lines.solid_capstyle": "butt", "path.simplify": False,
        "hatch.linewidth": 0.5,
    })


def figure(width_mm, height_mm):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def axes_mm(fig, left, bottom, width, height, **kw):
    """Axes placed in millimetres from the lower-left corner of the figure."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([left / W, bottom / H, width / W, height / H], **kw)


def canvas(fig):
    """Full-figure axes in millimetre coordinates (origin lower-left), for schematic drawing."""
    W, H = fig.get_size_inches() / MM
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return ax


def text_mm(fig, x, y, s, **kw):
    W, H = fig.get_size_inches() / MM
    kw.setdefault("fontsize", FS["annotation"])
    return fig.text(x / W, y / H, s, **kw)


def panel_letter(fig, x, y, letter):
    return text_mm(fig, x, y, letter, fontsize=FS["panel_letter"], fontweight="bold", ha="left", va="top")


def clean(ax, grid_axis=None):
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C["grid"], linewidth=LW["grid"])
        ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------- panel registry
_PANELS = {}
_LEGEND = {}


def register_panels(name, boxes):
    """boxes: {panel_id: (x0, y0_top, x1, y1_top)} in mm with the origin at the TOP-left (SVG convention).
    Written to R23D/qa/panel_boxes.json when the figure is saved."""
    _PANELS[name] = {k: [round(float(v), 3) for v in b] for k, b in boxes.items()}


def legend_entry(name, semantic, label, artist=None, face=None, edge=None, line=None):
    """Record a key/legend entry with the colours read back from its artist (or given for patches/text)."""
    if artist is not None:
        if hasattr(artist, "get_markerfacecolor"):
            face = artist.get_markerfacecolor() if artist.get_marker() not in ("None", None, "") else face
            edge = artist.get_markeredgecolor() if artist.get_marker() not in ("None", None, "") else edge
            line = artist.get_color() if artist.get_linestyle() not in ("None", "none", "") else line
        elif hasattr(artist, "get_facecolor"):
            face = artist.get_facecolor() if artist.get_fill() and artist.get_facecolor()[3] > 0 else None
            edge = artist.get_edgecolor() if artist.get_linewidth() > 0 else None
    rec = {"semantic": semantic, "label": label}
    for k, v in (("face", face), ("edge", edge), ("line", line)):
        rec[k] = hexkey(v) if v is not None and not (isinstance(v, str) and v == "none") else ""
    _LEGEND.setdefault(name, []).append(rec)


def _write_json_merge(path, key, value):
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    data[key] = value
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(sorted(data.items())), fh, indent=1, ensure_ascii=False)
        fh.write("\n")


def creator(name):
    unchanged = name in CFG["export"]["unchanged_figures"]
    pdf = CFG["export"]["creator_unchanged" if unchanged else "creator_changed"]
    short = pdf.replace(" (FreeSans)", "")
    return pdf, short


def save(fig, name, outdir=FIGDIR):
    if DRAFT:
        os.makedirs(DRAFT, exist_ok=True)
        fig.savefig(os.path.join(DRAFT, name + ".png"), dpi=200)
        _PDF_TAG["name"] = name
        fig.savefig(os.path.join(DRAFT, name + ".pdf"))
        fig.savefig(os.path.join(DRAFT, name + ".svg"), metadata={"Date": None})
        for reg, fn in ((_PANELS, "panel_boxes.json"), (_LEGEND, "legend_entries.json")):
            if name in reg:
                _write_json_merge(os.path.join(DRAFT, fn), name, reg[name])
        return
    os.makedirs(outdir, exist_ok=True)
    _PDF_TAG["name"] = name
    pdf_creator, short = creator(name)
    meta_pdf = {"CreationDate": None, "Creator": pdf_creator, "Producer": None}
    fig.savefig(os.path.join(outdir, name + ".pdf"), metadata=meta_pdf)
    fig.savefig(os.path.join(outdir, name + ".svg"), metadata={"Date": None, "Creator": short})
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=CFG["export"]["raster_dpi"], metadata={"Software": short})
    if name in _PANELS:
        _write_json_merge(os.path.join(RCC, "qa", "panel_boxes.json"), name, _PANELS[name])
    if name in _LEGEND:
        _write_json_merge(os.path.join(RCC, "qa", "legend_entries.json"), name, _LEGEND[name])


# ------------------------------------------------------------------------------------------- text QA
def _text_box(t, rend):
    """Extent of the glyphs only: an Annotation's own extent also covers its leader line, which is not text."""
    return Text.get_window_extent(t, rend)


def text_audit(fig):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    out = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = _text_box(t, rend)
        inside = (bb.x0 >= fb.x0 - 0.5 and bb.y0 >= fb.y0 - 0.5 and bb.x1 <= fb.x1 + 0.5 and bb.y1 <= fb.y1 + 0.5)
        out.append((t.get_text(), float(t.get_fontsize()), bool(inside), hexkey(t.get_color())))
    return out


def all_text_overlaps(fig, tol_mm=0.4):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    px_mm = fig.dpi / 25.4
    boxes = [(t.get_text(), _text_box(t, rend)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > tol_mm * px_mm and oy > tol_mm * px_mm:
                out.append((boxes[i][0], boxes[j][0]))
    return out


def qa_record(fig, name, allow_overlap=()):
    """Physical size and text audit, merged into R23D/qa/figure_receipts.json. Refuses to save a final figure
    with text below 8 pt, text outside the figure, overlapping text, or text whose colour has less than 4.5:1
    contrast on white (pairs in allow_overlap are deliberate superpositions and are recorded)."""
    txt = text_audit(fig)
    w_mm, h_mm = (fig.get_size_inches() / MM).tolist()
    ov = [list(p) for p in all_text_overlaps(fig) if tuple(p) not in allow_overlap]
    tcols = sorted({c for _, _, _, c in txt})
    rec = {"width_mm": round(w_mm, 2), "height_mm": round(h_mm, 2), "n_text": len(txt),
           "min_fontsize_pt": min(s for _, s, _, _ in txt), "max_fontsize_pt": max(s for _, s, _, _ in txt),
           "below_minimum": [s for s, z, _, _ in txt if z < FS["minimum_any_text"] - 1e-9],
           "outside_figure": [s for s, _, ins, _ in txt if not ins],
           "text_overlaps": ov, "allowed_superpositions": [list(p) for p in allow_overlap],
           "text_colours": {c: round(contrast(c), 2) for c in tcols},
           "text_low_contrast": [s for s, _, _, c in txt if c != "#FFFFFF" and contrast(c) < 4.5]}
    path = os.path.join(DRAFT, "receipts.json") if DRAFT else os.path.join(RCC, "qa", "figure_receipts.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_json_merge(path, name, rec)
    if rec["below_minimum"] or rec["outside_figure"] or rec["text_overlaps"] or rec["text_low_contrast"]:
        if DRAFT:
            print(f"DRAFT {name}: text QA would fail {rec}")
        else:
            raise SystemExit(f"{name}: text QA failed {rec}")
    return rec


# ------------------------------------------------------------------------------------------- provenance helpers
PLOT_FIELDS = ["figure", "panel", "element", "series", "row_label", "quantity", "x_point", "x_lo", "x_hi", "y",
               "marker", "filled", "transform", "source", "source_sha256", "key_path", "source_point", "source_lo",
               "source_hi", "readback_equal", "semantic", "colour_face", "colour_edge", "colour_line",
               "ci_y"]   # R23D: y of an interval drawn in its own lane (Figure 4b, S2); empty elsewhere


def colours_of(pt=None, seg=None):
    """Colours read back from a drawn marker artist and its interval segment."""
    out = {"colour_face": "", "colour_edge": "", "colour_line": ""}
    if pt is not None:
        fc = pt.get_markerfacecolor()
        out["colour_face"] = hexkey(fc) if not (isinstance(fc, str) and fc == "none") else "none"
        out["colour_edge"] = hexkey(pt.get_markeredgecolor())
    if seg is not None:
        out["colour_line"] = hexkey(seg.get_color())
    return out


def sha256(relpath):
    with open(os.path.join(ROOT, relpath), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def write_plotted(name, rows):
    out = os.path.join(DRAFT or os.path.join(RCC, "figures"), f"PLOTTED_{name}.tsv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PLOT_FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items() if k in PLOT_FIELDS})
    return out


def seg_point_offset(seg, pt, dy):
    """Read back an interval drawn in its own lane: the segment is horizontal at marker y + dy (dy exact)."""
    (x0, x1), (y0, y1) = seg.get_xdata(), seg.get_ydata()
    px, py = pt.get_xdata()[0], pt.get_ydata()[0]
    if not (y0 == y1 == py + dy):
        raise SystemExit("interval lane is not at the declared offset from its marker")
    return float(px), float(x0), float(x1), float(py), float(y0)


def seg_point(seg, pt):
    """Read back a horizontal interval segment and its marker (Line2D objects on one row)."""
    (x0, x1), (y0, y1) = seg.get_xdata(), seg.get_ydata()
    px, py = pt.get_xdata()[0], pt.get_ydata()[0]
    if not (y0 == y1 == py):
        raise SystemExit("segment and marker are not on one row")
    return float(px), float(x0), float(x1), float(py)


def assert_fits(fig, texts, x_max_mm, what):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for t in texts:
        x1 = t.get_window_extent(rend).x1 / fig.dpi * 25.4
        if x1 > x_max_mm:
            raise SystemExit(f"{what} too wide: {t.get_text()!r} ends at {x1:.1f} mm > {x_max_mm:.1f} mm")


def jload(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return json.load(fh)


def jget(obj, path):
    for part in path.strip("/").split("/"):
        obj = obj[part]
    return obj


def tsv(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))
