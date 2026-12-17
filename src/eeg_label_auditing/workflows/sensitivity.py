"""Post-outcome sensitivity analyses on cohort-level aggregates (RA-2 and the 9-of-128 flag count).

interval-rules     RA-2: every interval-contradiction flag of the recovery studies under its per-study rule (Path A:
                   Holm over cells and both sides, p < 0.05, network studies; Path B: min one-sided p < 0.025, DEAP,
                   HS-Stroke, low dose), under a uniform Path A or Path B, and per-side Holm. The stored per-study
                   flags stay primary; a uniform rule is a sensitivity analysis (owner decision open).
                   Input: recovery aggregates (recovery --kind network/segment/copies/lowdose) or an archive root.
These analyses read cohort-level aggregates only. They were defined after the outcomes were known.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("interval-rules", help="RA-2: interval-contradiction flags under per-study and uniform rules (aggregates)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--archive", default=None, help="archive root holding reports/r19/aggregate/*.json (see docs/DISPLAYS.md)")
    p.add_argument("--input", nargs="+", default=None, metavar="KIND:LABEL=PATH",
                   help="recovery aggregates, KIND in network, segment, copies, lowdose; e.g. segment:deap_arousal=results/arousal.json")
    p.add_argument("--out", required=True, help="output folder (RA2_interval_rule.tsv, RA2_summary.json)")
    p.set_defaults(func=run_interval_rules)
