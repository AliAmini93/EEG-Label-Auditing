"""Post-outcome sensitivity analyses on cohort-level aggregates (RA-2 and the 9-of-128 flag count).

interval-rules     RA-2: every interval-contradiction flag of the recovery studies under its per-study rule (Path A:
                   Holm over the decoders of one route and both sides, p < 0.05, network studies; Path B: min one-sided p < 0.025, DEAP,
                   HS-Stroke, low dose), under a uniform Path A or Path B, and per-side Holm. The stored per-study
                   flags stay primary; a uniform rule is a sensitivity analysis (owner decision open).
                   Input: recovery aggregates (recovery --kind network/segment/copies/lowdose) or an archive root.
contrast-table     RA-1: rows of the RA-1 family (needs matched-analyse --sensitivity ra1), of the E1-P LD-IRL contrasts
                   (Holm over all 14) and of S8, each with method-10 and method-8 intervals and both classifications.
recheck-contrasts  recompute every derived column of a contrast table from its counts and guard columns (for an
                   archived table whose participant-level units are not available).
waveform-weighting RA-3: HS-Stroke waveform-flip cells weighted by row (historical) and by distinct waveform, with three
                   declared A0 clip counts; reads copies units (participant level, private); writes cohort aggregates.
compare-verdicts   RA-4: boolean decisions and E* errors of two outputs of one analysis, e.g. recovery with
                   --a0-clip n_conf (historical) and --a0-clip n0.
decision-flags     E2: every decision of recovery outputs under the reported variant (R) and an alternative (e.g.
                   recovery --variant ARMS_C), counted per study ("9 of 128"); or recounted from an archived E2 aggregate.
label-sequence     R19-H: same-label share of the true labels at lags 1-4 within recording runs (re-derived; the original
                   producer was not preserved). Reads y and rec_run of unit files (participant level); writes cohort means.
estar-inventory    RA-7: the 64-row E* inventory (58 distinct cells + 6 nested Lee2019 40-of-54 rows), each row checked
                   against its cohort-level source in an archive root.
interval-rules, contrast-table, recheck-contrasts, compare-verdicts, decision-flags and estar-inventory read
cohort-level aggregates; waveform-weighting and label-sequence read participant-level unit files and write cohort-level
aggregates. All were defined after the outcomes were known.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import contrasts, ra, sequence
from .. import recovery as es
from .. import interval_rules as ir
from .. import units

KINDS = ("network", "segment", "copies", "lowdose")


def _inputs(specs: list[str]) -> dict:
    out: dict = {}
    for s in specs:
        try:
            kind, rest = s.split(":", 1)
            label, path = rest.split("=", 1)
        except ValueError:
            raise SystemExit(f"--input {s!r}: expected KIND:LABEL=PATH") from None
        if kind not in KINDS:
            raise SystemExit(f"--input {s!r}: KIND must be one of {', '.join(KINDS)}")
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(str(p))
        out.setdefault(kind, {})[label] = json.loads(p.read_text(encoding="utf-8"))
    return out


def run_interval_rules(a) -> int:
    if bool(a.archive) == bool(a.input):
        raise SystemExit("give either --archive ROOT or one or more --input KIND:LABEL=PATH")
    if a.archive:
        missing = [rel for m in ir.ARCHIVE.values() for rel in m.values() if not (Path(a.archive) / rel).is_file()]
        if missing:
            raise FileNotFoundError(f"archive root lacks {missing[0]} (and {len(missing) - 1} more)")
        prim, extra = ir.from_archive(a.archive)
    else:
        prim, extra = ir.families(_inputs(a.input))
    res = ir.analyse(prim, extra)
    out = Path(a.out)
    units.atomic_tsv(out / "RA2_interval_rule.tsv", res["rows"],
                     ("RA-2 interval-contradiction rule sensitivity (post-outcome); per-study flags stay primary",))
    units.atomic_json(out / "RA2_summary.json", res["summary"])
    s = res["summary"]
    print(f"{s['checks']['rows']} cell rows; stored flags reproduced by their own rule: "
          f"{s['checks']['historical_flags_reproduced_by_their_own_rule']}; changed under uniform Path A: {len(s['changed_under_path_A'])}; "
          f"under uniform Path B: {len(s['changed_under_path_B'])}")
    return 0


def run_contrast_table(a) -> int:
    src = Path(a.analysis)
    if not src.is_file():
        raise FileNotFoundError(str(src))
    rows, summary = contrasts.table(json.loads(src.read_text(encoding="utf-8")))
    out = Path(a.out)
    units.atomic_tsv(out / "RA1_contrasts.tsv", rows, ("RA-1 sensitivity comparison (post-outcome) with the frozen E1-P and S8 rows; "
                                                      "intervals: Newcombe 1998 method 10 and method 8 (legacy)",))
    units.atomic_json(out / "RA1_summary.json", summary)
    print(f"{len(rows)} contrast rows; Holm-significant with IRL detecting more: {summary['holm_significant_IRL_more']}"
          + ("" if summary["RA1_present"] else " (no RA-1 family in the input: run matched-analyse --sensitivity ra1)"))
    return 0


def run_recheck_contrasts(a) -> int:
    src = Path(a.table)
    if not src.is_file():
        raise FileNotFoundError(str(src))
    rows, summary = contrasts.recheck(units.read_tsv(src), a.tolerance)
    out = Path(a.out)
    units.atomic_tsv(out / "CONTRAST_RECHECK.tsv", rows, ("recomputed from counts and guard columns",))
    units.atomic_json(out / "CONTRAST_RECHECK.json", summary)
    print(f"{summary['rows']} rows, {summary['mismatches']} mismatches, max abs numeric difference {summary['max_abs_numeric_difference']:.3g}")
    return 0 if summary["mismatches"] == 0 else 5


def run_waveform_weighting(a) -> int:
    from .. import runtime
    runtime.quiet_known_warnings()
    pw = [ra.waveform_participant(u, pid if a.check_flip_stream else None) for pid, u in es.iter_units(a.units, check="all")]
    if not pw:
        raise FileNotFoundError("no copies units")
    rows, mat, summary = ra.copies_weighting(pw)
    out = Path(a.out)
    units.atomic_tsv(out / "RA3_waveform_weighting.tsv", rows, ("RA-3 evaluation weighting of the waveform-flip cells (post-outcome; no retraining)",))
    units.atomic_tsv(out / "RA3_shifts_materiality.tsv", mat, ("paired shifts, equal-waveform minus equal-row; materiality criteria declared in advance of this port",))
    units.atomic_json(out / "RA3_summary.json", summary)
    print(f"{summary['participants']} participants; material: {summary['material']}; grouping checks: {summary['waveform_grouping_checks']}")
    return 0


def run_compare_verdicts(a) -> int:
    base, alt = (json.loads(Path(x).read_text(encoding="utf-8")) for x in (a.base, a.alternative))
    n, changed = ra.changed_verdicts(base, alt)
    shifts = ra.estar_shifts(base, alt)
    out = Path(a.out)
    units.atomic_tsv(out / "VERDICTS_CHANGED.tsv", changed or [{"path": "", "base": None, "alternative": None}],
                     (f"{n} boolean leaves compared; {len(changed)} changed",))
    if shifts:
        units.atomic_tsv(out / "ESTAR_SHIFTS.tsv", shifts, ("E* error per node: alternative minus base, percentage points",))
    units.atomic_json(out / "VERDICTS_SUMMARY.json", {"boolean_leaves_compared": n, "boolean_leaves_changed": len(changed),
                                                      "estar_nodes": len(shifts), "estar_material_ge_0.25pp": sum(s["material_ge_0.25pp"] for s in shifts),
                                                      "estar_max_abs_shift_pp": max((abs(s["shift_pp"]) for s in shifts), default=0.0)})
    print(f"{n} boolean leaves compared, {len(changed)} changed; {len(shifts)} E* nodes")
    return 0


def run_estar_inventory(a) -> int:
    inv = units.read_tsv(a.inventory)
    rows, summary = ra.inventory(inv, a.archive, a.tolerance)
    out = Path(a.out)
    units.atomic_tsv(out / "RA7_inventory.tsv", rows, ("RA-7 E* inventory by cohort",))
    units.atomic_json(out / "RA7_summary.json", summary)
    c = summary["checks"]
    ok = c["rows_equal_to_source"] == c["rows"] and c["nested_rows_have_parent"] and c["no_duplicate_row"]
    print(f"{c['rows']} rows ({summary['counts']['distinct']} distinct + {summary['counts']['nested']} nested); equal to source: "
          f"{c['rows_equal_to_source']}; max difference {c['max_abs_difference_pp']:.2e} pp")
    return 0 if ok else 5


def run_decision_flags(a) -> int:
    if bool(a.study) == bool(a.e2_archive):
        raise SystemExit("give either --study LABEL=KIND:BASE[,ALT] ... or --e2-archive PATH")
    if a.e2_archive:
        rows, summary = ra.decision_flags_from_e2(json.loads(Path(a.e2_archive).read_text(encoding="utf-8")))
    else:
        st = {}
        for s in a.study:
            try:
                lab, rest = s.split("=", 1)
                kind, paths = rest.split(":", 1)
            except ValueError:
                raise SystemExit(f"--study {s!r}: expected LABEL=KIND:BASE[,ALT]") from None
            ps = paths.split(",")
            for x in ps:
                if not Path(x).is_file():
                    raise FileNotFoundError(x)
            load = lambda x: json.loads(Path(x).read_text(encoding="utf-8"))                                  # noqa: E731
            st[lab] = (kind, load(ps[0]), load(ps[1]) if len(ps) > 1 else None)
        rows, summary = ra.decision_flags(st)
    out = Path(a.out)
    units.atomic_tsv(out / "DECISION_FLAGS.tsv", rows, ("decisions are sub-criteria of shared cells, not independent findings",))
    units.atomic_json(out / "DECISION_FLAGS_SUMMARY.json", summary)
    print(f"recovery decisions changed: {summary['recovery_changed']} {summary['recovery_changed_by_direction']}")
    return 0


def run_label_sequence(a) -> int:
    seqs = []
    for _, u in es.iter_units(a.units, check="design"):
        if "rec_run" not in u:
            raise SystemExit("units lack rec_run (the recording run of each trial)")
        seqs.append((u["y"].astype(np.int64), u["rec_run"].astype(np.int64)))
    if not seqs:
        raise FileNotFoundError("no units")
    res = {a.label: sequence.cohort(seqs, tuple(range(1, a.max_lag + 1)))}
    units.atomic_json(a.out, res)
    r = res[a.label]
    print(f"{r['participants']} participants; lag-1 same-label share {r['share_same_label_at_lag1']['mean']:.4f} "
          f"(expected if shuffled {r['expected_if_shuffled_without_replacement']:.4f})")
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("interval-rules", help="RA-2: interval-contradiction flags under per-study and uniform rules (aggregates)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--archive", default=None, help="archive root holding reports/r19/aggregate/*.json (see docs/WORKFLOWS.md section 8)")
    p.add_argument("--input", nargs="+", default=None, metavar="KIND:LABEL=PATH",
                   help="recovery aggregates, KIND in network, segment, copies, lowdose; e.g. segment:deap_arousal=results/arousal.json")
    p.add_argument("--out", required=True, help="output folder (RA2_interval_rule.tsv, RA2_summary.json)")
    p.set_defaults(func=run_interval_rules)
    p = sub.add_parser("contrast-table", help="RA-1: contrast table of LD-HTc vs IRL with the frozen E1-P and S8 rows (aggregates)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--analysis", required=True, help="matched-analyse output JSON (with --sensitivity ra1 for the RA-1 rows)")
    p.add_argument("--out", required=True, help="output folder (RA1_contrasts.tsv, RA1_summary.json)")
    p.set_defaults(func=run_contrast_table)
    p = sub.add_parser("recheck-contrasts", help="recompute a contrast table from its counts and guard columns (aggregates)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--table", required=True, help="contrast table (TSV, columns as written by contrast-table)")
    p.add_argument("--tolerance", type=float, default=1e-9, help="absolute tolerance for floats (default 1e-9)")
    p.add_argument("--out", required=True, help="output folder (CONTRAST_RECHECK.tsv, CONTRAST_RECHECK.json)")
    p.set_defaults(func=run_recheck_contrasts)
    p = sub.add_parser("waveform-weighting", help="RA-3: HS-Stroke waveform-flip cells weighted by row and by waveform (copies units)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--units", nargs="+", required=True, metavar="DIR", help="copies units (build-store copies + refits)")
    p.add_argument("--check-flip-stream", action="store_true", help="also check the flips against the historical HS-Stroke stream")
    p.add_argument("--out", required=True, help="output folder (RA3_*.tsv, RA3_summary.json)")
    p.set_defaults(func=run_waveform_weighting)
    p = sub.add_parser("compare-verdicts", help="RA-4: changed boolean decisions and E* shifts between two outputs of one analysis",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--base", required=True, help="output JSON of the reported analysis (e.g. recovery --a0-clip n_conf)")
    p.add_argument("--alternative", required=True, help="output JSON of the sensitivity run (e.g. recovery --a0-clip n0)")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_compare_verdicts)
    p = sub.add_parser("estar-inventory", help="RA-7: the E* inventory rows against their cohort-level sources",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--inventory", required=True, help="PLOTTED_figS_estar_inventory.tsv (make-displays figure_data/)")
    p.add_argument("--archive", required=True, help="archive root holding the recovery aggregates named in the inventory")
    p.add_argument("--tolerance", type=float, default=1e-9)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_estar_inventory)
    p = sub.add_parser("decision-flags", help="E2: decisions of recovery outputs under two estimator variants (the 9-of-128 count)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--study", nargs="+", default=None, metavar="LABEL=KIND:BASE[,ALT]",
                   help="recovery outputs; KIND in classical, network, segment, copies, lowdose; BASE = variant R, ALT = e.g. ARMS_C")
    p.add_argument("--e2-archive", default=None, help="archived E2 sensitivity aggregate (recount of its recovery decisions)")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_decision_flags)
    p = sub.add_parser("label-sequence", help="R19-H: same-label share of true labels at lags 1-4 within runs (re-derived)",
                       description=sequence.__doc__, formatter_class=fmt)
    p.add_argument("--units", nargs="+", required=True, metavar="DIR", help="unit files with y and rec_run in acquisition order")
    p.add_argument("--label", default="cohort", help="key of the output object (e.g. lee2019)")
    p.add_argument("--max-lag", type=int, default=4)
    p.add_argument("--out", required=True, help="output JSON")
    p.set_defaults(func=run_label_sequence)
