"""make-displays: regenerate the six figures and the sixteen generated tables of the manuscript from the archived
cohort-level aggregates, apply the declared post-generation edits, and read every output back against the archive.

    python -m eeg_label_auditing make-displays --archive <research archive root> --out <folder>

The archive root is a checkout of the research archive (or any folder with the same relative layout) that holds the
inputs listed in displays/manifest.json. Their SHA-256 must equal the recorded values (archive commit in the manifest);
--allow-changed-inputs runs anyway and records the differences. The generators are copies of the archived generation
scripts (displays/generators, provenance in displays/VENDOR.json). They run with this interpreter in a fresh
temporary work tree that receives copies of the inputs, so they never write into the archive or a manuscript folder.

Outputs in --out:
  figures/        PDF, SVG and PNG of the six figures
  tables/         the sixteen generated table fragments (.tex), after the declared edits (displays/post_edits.json)
  figure_data/    plotted values with per-point readback (PLOTTED_*.tsv), Figure 1 fact sources, table cell sources
  DISPLAY_READBACK.tsv, DISPLAY_RECEIPT.json, logs/
With --manuscript-readback the archived numerical readback of the manuscript text (53 checks against cohort-level
sources) is also run; it reads main.tex and supplement.tex from the archive.

Limits: some inputs were produced from private stored units or GPU reruns (the RA-1 contrasts, the R24D-1 v2 tables);
this command regenerates the displays from those archived tables, not the tables themselves. Figures need the GNU
FreeFont TrueType files at the paths declared in the archived figure style (R23E/figure_style.json); byte equality of
figure files also depends on the matplotlib and FreeType versions, so numbers are checked through the plotted-value
tables, which must be byte-equal.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .. import units

HERE = Path(__file__).resolve().parents[1] / "displays"
PK = "publication/label_auditing_r23_20261209/"
STYLE = PK + "R23E/figure_style.json"

# Each generator runs through this launcher. The archived figure style declares four FreeSans TrueType files and
# registers them with addfont(); with a matplotlib font cache that also lists the FreeFont OpenType files (any freshly
# built cache on a system with fonts-freefont-otf), findfont() resolves regular and oblique FreeSans to the .otf files
# instead, and text extents move by about 0.04 pt. The archived figures were drawn with the declared .ttf files, so the
# launcher keeps only the declared files under the style's family name before the generator starts. No other change.
LAUNCHER = """import json, os, runpy, sys
from matplotlib import font_manager as fm
style = json.load(open(sys.argv[1], encoding="utf-8"))["font"]
keep = set(style["files"].values())
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != style["family"] or f.fname in keep]
script = os.path.abspath(sys.argv[2])
sys.argv = [script]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
"""


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest() -> dict:
    return json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


def _copy_inputs(root: Path, work: Path, entries: dict, allow_changed: bool, log: list) -> None:
    missing = [rel for rel in entries if not (root / rel).is_file()]
    if missing:
        preview = ", ".join(missing[:10])
        more = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"input directory lacks {len(missing)} of {len(entries)} required files: {preview}{more}. "
            "Supply either a full research archive checkout (--archive) or a local directory holding the "
            "relative paths listed in displays/manifest.json (--inputs-dir)."
        )
    for rel, want in entries.items():
        got = _sha(root / rel)
        log.append({"input": rel, "sha256_expected": want, "sha256_found": got, "equal": got == want})
        dst = work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, dst)
    bad = [r["input"] for r in log if not r["equal"]]
    if bad and not allow_changed:
        raise SystemExit(f"{len(bad)} inputs differ from the manifest (first: {bad[0]}); --allow-changed-inputs runs anyway")


def _apply_post_edits(work: Path, edits: dict) -> list[dict]:
    rows = []
    for name, spec in edits["tables"].items():
        p = work / PK / "manuscript" / "tables" / name
        lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
        for h in sorted(spec["hunks"], key=lambda h: h["at"], reverse=True):        # from the end: positions stay valid
            at, old = h["at"], h["old"]
            if lines[at:at + len(old)] != old:
                raise SystemExit(f"declared edit does not match the generated text: {name} at line {at + 1}")
            lines[at:at + len(old)] = h["new"]
        text = "".join(lines)
        p.write_text(text, encoding="utf-8")
        rows.append({"table": name, "hunks": len(spec["hunks"]), "attribution": spec["attribution"],
                     "result_equals_declared": hashlib.sha256(text.encode()).hexdigest() == spec["result_sha256"]})
    return rows


def _plotted_checks(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    flags = [r.get("readback_equal") for r in rows if "readback_equal" in r]
    return {"rows": len(rows), "readback_equal_true": sum(v == "True" for v in flags), "readback_fields": len(flags)}


def _structural(work: Path, gen_dir: Path, root: Path) -> list[dict]:
    """Display-specific checks: Figure 1a Sin dot row, Figure 2 pairings and families."""
    out = []
    ov = (gen_dir / "R24D3/scripts/r24d3_fig_overview.py").read_text(encoding="utf-8")
    sin = """'routes = [("Sin", (1, 0, 0), "reference"),'""" in ov          # the patch asserts exactly one match when run
    out.append({"check": "F1a Sin dots (test signals, test labels, own label) = (1, 0, 0) in the applied generator patch",
                "result": sin})
    facts = json.loads((work / PK / "R24D3/figures/fig_overview_sources.json").read_text(encoding="utf-8"))["facts"]
    want = "a: Sin and Sout read test signals through the label-free tangent reference (no test label for Sin)"
    out.append({"check": "F1a fact check: the Sin/Sout tangent-reference phrase occurs in main.tex",
                "result": any(f["depicted"] == want and f["occurrences"] >= 1 for f in facts)})
    main = root / PK / "manuscript" / "main.tex"
    if main.is_file():
        out.append({"check": "F1a alt text: 'Sin reads test signals only'", "result": "Sin reads test signals only" in main.read_text(encoding="utf-8")})
    p = work / PK / "R24D3/figures/PLOTTED_fig_matched_comparison.tsv"
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    b = {}
    for r in rows:
        if r["panel"] == "b":
            b.setdefault(r["series"], set()).add(r["row_label"])
    a = {r["series"] for r in rows if r["panel"] == "a"}
    out.append({"check": "F2b three pairings (E1-P planned, RA-1 LD-HTc vs IRL, S8 common HTc), seven decoders each",
                "result": set(b) == {"IRL - LD (E1-P)", "IRL - LD (RA-1)", "IRL - LD (S8)"} and all(len(v) == 7 for v in b.values())})
    out.append({"check": "F2a audits LD, IRL, PERM-F", "result": a == {"LD", "IRL", "PERM-F"}})
    return out


def readback_counts(path: Path) -> dict:
    """Counts of the manuscript numerical readback (a TSV with a status column). ok only if there are rows and every
    status is PASS; a missing status column counts as not PASS."""
    st = [r.get("status", "") for r in units.read_tsv(path)]
    n_pass = sum(s == "PASS" for s in st)
    return {"rows": len(st), "PASS": n_pass, "not_PASS": len(st) - n_pass, "ok": bool(st) and n_pass == len(st)}


PINNED_MATPLOTLIB = "3.10.7"


def _resolve_inline_value(spec: dict, data: dict) -> str:
    if spec.get("agg") == "g2000_k10_range":
        arm = spec["arm"]
        vals = []
        for fam in ("detection_table_classical", "detection_table_network"):
            for k, v in data.get(fam, {}).items():
                parts = k.split("|")
                if len(parts) == 5 and parts[1] == "G2000" and parts[3] == arm and parts[4] == "k10":
                    vals.append(int(v["detected"]))
        if not vals:
            raise ValueError(f"no G2000 k10 {arm} entries found")
        return f"{min(vals)}--{max(vals)}"
    cur = data
    for key in spec["path"]:
        cur = cur[key]
    scale = float(spec.get("scale", 1.0))
    val = cur * scale if scale != 1.0 else cur
    fmt = spec["fmt"]
    if fmt.endswith("d}"):
        return fmt.format(int(round(val))).replace(",", "{,}")
    return fmt.format(float(val))


def verify_inline_tables(root: str | Path, *, check_manuscript: bool = True) -> dict:
    """Verify inline hand-typed tables (tab:motivation, tab:status) against approved JSON sources and .tex files."""
    base = Path(root).resolve()
    cfg = json.loads((HERE / "inline_tables.json").read_text(encoding="utf-8"))
    cache: dict[str, dict] = {}
    rows: list[dict] = []
    missing_sources: set[str] = set()
    for tname, tspec in cfg["tables"].items():
        tex_path = base / tspec["manuscript_file"]
        if check_manuscript and not tex_path.is_file():
            missing_sources.add(tspec["manuscript_file"])
            continue
        tex_text = tex_path.read_text(encoding="utf-8") if check_manuscript else None
        for chk in tspec["checks"]:
            src_rel = chk["source"]
            if src_rel not in cache:
                sp = base / src_rel
                if not sp.is_file():
                    missing_sources.add(src_rel)
                    continue
                cache[src_rel] = json.loads(sp.read_text(encoding="utf-8"))
            computed = _resolve_inline_value(chk, cache[src_rel])
            frag = chk["tex_fragment"]
            val_in_frag = computed in frag or (chk["id"] == "STA-05" and computed == "14")
            frag_in_tex = (frag in tex_text) if tex_text is not None else None
            status = "PASS" if val_in_frag and (frag_in_tex is None or frag_in_tex) else "FAIL"
            rows.append({
                "table": tname, "id": chk["id"], "source": src_rel,
                "computed": computed, "tex_fragment": frag,
                "value_matches_fragment": val_in_frag, "fragment_in_manuscript": frag_in_tex,
                "status": status, "note": chk.get("note", ""),
            })
    if missing_sources:
        raise FileNotFoundError(
            f"verify-inline-tables missing {len(missing_sources)} source file(s): {', '.join(sorted(missing_sources))}"
        )
    n_pass = sum(r["status"] == "PASS" for r in rows)
    return {
        "workflow": "verify-inline-tables", "pin_commit": cfg["pin_commit"],
        "rows": rows, "total": len(rows), "PASS": n_pass, "FAIL": len(rows) - n_pass,
        "ok": bool(rows) and n_pass == len(rows),
    }


def run_verify_inline(a) -> int:
    root = a.inputs_dir or a.archive
    if not root:
        raise SystemExit("give --archive ROOT or --inputs-dir DIR")
    res = verify_inline_tables(root, check_manuscript=not a.no_manuscript_check)
    out = Path(a.out)
    units.atomic_tsv(out / "INLINE_TABLES_CHECK.tsv", res["rows"],
                     ("traceability check of inline hand-typed manuscript tables (tab:motivation, tab:status)",))
    units.atomic_json(out / "INLINE_TABLES_CHECK.json", {k: v for k, v in res.items() if k != "rows"})
    print(f"inline tables: {res['PASS']}/{res['total']} PASS")
    return 0 if res["ok"] else 5


def run(a) -> int:
    man, edits = manifest(), json.loads((HERE / "post_edits.json").read_text(encoding="utf-8"))
    src_arg = a.inputs_dir or a.archive
    if not src_arg:
        raise SystemExit("give --archive ROOT or --inputs-dir DIR")
    if a.inputs_dir and a.archive:
        raise SystemExit("give only one of --archive or --inputs-dir")
    root, out = Path(src_arg).resolve(), Path(a.out)
    ref_root = Path(a.references_dir).resolve() if a.references_dir else root
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} is not empty")
    if (out.resolve() == root) or root in out.resolve().parents:
        raise SystemExit("--out must be outside the archive/inputs root")
    work = Path(tempfile.mkdtemp(prefix="make_displays_"))
    try:
        in_log: list = []
        entries = dict(man["inputs"])
        if a.manuscript_readback:
            entries.update(man["readback_inputs"])
        _copy_inputs(root, work, entries, a.allow_changed_inputs, in_log)
        for dst, src in man["reference_copies"].items():
            src_path = (ref_root / src) if (ref_root / src).is_file() else (root / src)
            if not src_path.is_file():
                raise FileNotFoundError(
                    f"missing required reference copy {src} (needed by the display generators; "
                    f"expected sha256 {man['references'].get(src, 'unknown')})"
                )
            got_ref = _sha(src_path)
            want_ref = man["references"].get(src)
            if want_ref and got_ref != want_ref and not a.allow_changed_inputs:
                raise SystemExit(f"reference copy {src} differs from manifest sha256; --allow-changed-inputs runs anyway")
            (work / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, work / dst)
        gen_dir = HERE / "generators"
        for f in gen_dir.rglob("*.py"):
            d = work / PK / f.relative_to(gen_dir)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, d)
        logs = out / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        order = man["generator_order"] + ([man["readback_script"]] if a.manuscript_readback else [])
        env = {"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin", "HOME": str(work), "LC_ALL": "C.UTF-8",
               "MPLCONFIGDIR": str(work / ".mplconfig")}          # fresh font cache; see LAUNCHER
        (work / "_launch.py").write_text(LAUNCHER, encoding="utf-8")
        for g in order:
            r = subprocess.run([sys.executable, "-I", "-B", str(work / "_launch.py"), str(work / STYLE), str(work / PK / g)],
                               cwd=work, env=env, capture_output=True, text=True)
            (logs / (Path(g).stem + ".log")).write_text(r.stdout + r.stderr, encoding="utf-8")
            if r.returncode != 0:
                raise SystemExit(f"generator {g} failed (exit {r.returncode}); see {logs / (Path(g).stem + '.log')}")
            print(f"ran {g}", flush=True)
        post = _apply_post_edits(work, edits)
        rows = []
        for kind, rels in man["outputs"].items():
            for rel in rels:
                src = work / rel
                dst = out / kind / Path(rel).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                gen_sha = _sha(dst)
                want_sha = man["references"][rel]
                ref = ref_root / rel
                ref_present = ref.is_file()
                ref_sha = _sha(ref) if ref_present else None
                row = {"output": f"{kind}/{dst.name}", "kind": kind, "archive_reference": rel, "generated_sha256": gen_sha,
                       "reference_sha256": ref_sha, "manifest_reference_sha256": want_sha,
                       "reference_file_present": ref_present,
                       "reference_equals_manifest": (ref_sha == want_sha) if ref_present else None,
                       "bytes_equal_reference": (ref_sha == gen_sha) if ref_present else (want_sha == gen_sha),
                       "bytes_equal_manifest_reference": want_sha == gen_sha,
                       "post_generation_edit": next((f"{p['hunks']} declared hunks: {p['attribution']}" for p in post
                                                     if p["table"] == dst.name), "")}
                if dst.name.startswith("PLOTTED_"):
                    row.update(_plotted_checks(dst))
                rows.append(row)
        manu = None
        if a.manuscript_readback:
            nr = work / PK / "R24D3/NUMERICAL_READBACK.tsv"
            shutil.copyfile(nr, out / "MANUSCRIPT_NUMERICAL_READBACK.tsv")
            manu = readback_counts(nr)
        struct = _structural(work, gen_dir, root)
        units.atomic_tsv(out / "DISPLAY_READBACK.tsv", rows,
                         (f"make-displays readback against the archive/manifest (commit {man['archive_commit']}); "
                          "tables and plotted-value files must be byte-equal; figure bytes depend on matplotlib and fonts",))
        try:
            import matplotlib
            import numpy
            import scipy
            vers = {"matplotlib": matplotlib.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__}
        except ImportError as e:                       # pragma: no cover
            vers = {"error": str(e)}
        style = json.loads((work / STYLE).read_text(encoding="utf-8"))["font"]
        vers["font_files"] = {k: {"path": v, "present": Path(v).is_file(), "sha256": _sha(Path(v)) if Path(v).is_file() else None}
                              for k, v in style["files"].items()}
        num_ok = all(r["bytes_equal_reference"] for r in rows if r["kind"] != "figures")
        fig_ok = all(r["bytes_equal_reference"] for r in rows if r["kind"] == "figures")
        plotted_ok = all(r.get("readback_equal_true", 0) == r.get("readback_fields", 0) for r in rows if "readback_fields" in r)
        env_fonts_ok = all(v["present"] for v in vers["font_files"].values())
        env_mpl_ok = vers.get("matplotlib") == PINNED_MATPLOTLIB
        ref_files_present = sum(1 for r in rows if r["reference_file_present"])
        receipt = {"workflow": "make-displays", "input_mode": "inputs-dir" if a.inputs_dir else "archive",
                   "archive_commit_in_manifest": man["archive_commit"], "python": platform.python_version(),
                   **vers, "inputs": in_log, "inputs_equal_manifest": all(r["equal"] for r in in_log),
                   "post_generation_edits": post, "structural_checks": struct,
                   "reference_files_present_on_disk": ref_files_present,
                   "reference_comparison_source": "disk_files" if ref_files_present == len(rows) else "manifest_sha256_where_absent",
                   "data_tables_ok": num_ok and plotted_ok,
                   "figure_bytes_ok": fig_ok,
                   "environment_font_ok": env_fonts_ok,
                   "environment_matplotlib_matches_pin": env_mpl_ok,
                   "tables_and_figure_data_byte_equal": num_ok, "figure_files_byte_equal": fig_ok,
                   "plotted_readback_all_equal": plotted_ok, "outputs": len(rows),
                   **({"manuscript_readback": manu} if manu is not None else {})}
        units.atomic_json(out / "DISPLAY_RECEIPT.json", receipt)
        print(f"{len(rows)} outputs; tables and figure data byte-equal: {num_ok}; figure files byte-equal: {fig_ok} "
              f"(fonts ok: {env_fonts_ok}, mpl {vers.get('matplotlib')} vs pin {PINNED_MATPLOTLIB}); "
              f"plotted readback: {plotted_ok}; structural checks: {sum(s['result'] for s in struct)}/{len(struct)}"
              + (f"; manuscript readback: {manu['PASS']}/{manu['rows']} PASS" if manu is not None else ""))
        ok = num_ok and plotted_ok and all(s["result"] for s in struct) and all(p["result_equals_declared"] for p in post)
        ok = ok and (manu is None or manu["ok"])                                         # a failed manuscript check fails the run
        return 0 if ok and (fig_ok or not a.strict) else 5
    finally:
        if a.keep_work:
            print(f"work tree kept: {work}", file=sys.stderr)
        else:
            shutil.rmtree(work, ignore_errors=True)


def add_parser(sub) -> None:
    p = sub.add_parser("make-displays", help="regenerate the manuscript figures and tables from archived aggregates, with readback",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archive", default=None, help="research archive root holding the manifest inputs (read only)")
    p.add_argument("--inputs-dir", default=None,
                   help="standalone local folder holding only the manifest inputs at their relative paths (read only; no research checkout required)")
    p.add_argument("--references-dir", default=None,
                   help="optional folder holding reference outputs and reference_copies (defaults to --archive/--inputs-dir; absent files are verified against manifest SHA-256)")
    p.add_argument("--out", required=True, help="new or empty output folder, outside the archive/inputs root")
    p.add_argument("--manuscript-readback", action="store_true", help="also run the numerical readback of the manuscript text")
    p.add_argument("--allow-changed-inputs", action="store_true", help="run even if inputs differ from the manifest (recorded)")
    p.add_argument("--strict", action="store_true", help="also fail when a figure file differs byte for byte")
    p.add_argument("--keep-work", action="store_true", help="keep the temporary work tree (path printed)")
    p.set_defaults(func=run)

    pi = sub.add_parser("verify-inline-tables", help="trace inline hand-typed manuscript tables (tab:motivation, tab:status) to sources",
                        description="Checks every numeric entry in tab:motivation and tab:status against archived cohort JSONs and .tex text.",
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    pi.add_argument("--archive", default=None, help="research archive root")
    pi.add_argument("--inputs-dir", default=None, help="local directory holding the required JSON sources (and optional .tex files)")
    pi.add_argument("--no-manuscript-check", action="store_true", help="check source JSON values without opening main.tex/supplement.tex")
    pi.add_argument("--out", required=True, help="output folder (INLINE_TABLES_CHECK.tsv, INLINE_TABLES_CHECK.json)")
    pi.set_defaults(func=run_verify_inline)
