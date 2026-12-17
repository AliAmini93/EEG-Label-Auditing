#!/usr/bin/env python3
"""R24D-3: Figure 1 (study overview, schematic) with the Sin row of panel a corrected.

The R23E generator (R23E/scripts/r23e_fig_overview.py, read-only) drew Sin as reading nothing from the held-out set,
(0, 0, 0). Sin and Sout compute the tangent space at the label-free Karcher mean of all windows, test windows included
(src/pmis_r18 run_selection), so Sin reads test signals but no test label: (1, 0, 0) (repair A2).

This script reads the R23E generator source, applies three exact replacements (each asserted to occur exactly once),
and executes the result with the R23E style module redirected so that its records are written under R24D3/:
  1. the Sin row of the panel-a dot table, (0, 0, 0) -> (1, 0, 0);
  2. the depicted-fact entry for Sin and its main.tex phrase (asserted present in main.tex by the generator);
  3. an added fact for the label-free tangent reference of Sin and Sout.
Nothing else in the figure changes. Output: manuscript/figures/fig_overview.{pdf,svg,png}; records:
R24D3/qa/figure_receipts.json, R24D3/figures/fig_overview_sources.json.
Run from the repository root (see r24d3_common.py).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r24d3_common as c  # noqa: E402

R23E_SCRIPTS = os.path.join(c.PKG, "R23E", "scripts")
sys.path.insert(0, R23E_SCRIPTS)
import r23e_style as st  # noqa: E402

st.RCC = st.RCP = c.OUT          # records of this run go to R24D3/ (qa/, figures/)
os.makedirs(os.path.join(c.OUT, "qa"), exist_ok=True)
os.makedirs(os.path.join(c.OUT, "figures"), exist_ok=True)

SRC = os.path.join(R23E_SCRIPTS, "r23e_fig_overview.py")
with open(SRC, encoding="utf-8") as fh:
    code = fh.read()

EDITS = [
    ('routes = [("Sin", (0, 0, 0), "reference"),',
     'routes = [("Sin", (1, 0, 0), "reference"),'),
    ('    ("a: Sin selects inside each training fold (reads no held-out data)", "inside each training fold"),\n',
     '    ("a: Sin selects inside each training fold", "inside each training fold"),\n'
     '    ("a: Sin and Sout read test signals through the label-free tangent reference (no test label for Sin)",\n'
     '     "use the label-free mean of all windows, test windows included; Sin therefore reads test signals but no test label"),\n'),
    ('    ("a: Sout reads test labels (selection on all trials)", "once on all trials (TS+LR)"),\n',
     '    ("a: Sout reads test labels (selection on all trials)", "once on all trials (TS+LR)"),\n'
     '    ("a: Sin/Sout tangent space in caption", "both in a tangent space computed without labels from all windows"),\n'),
]
for old, new in EDITS:
    n = code.count(old)
    if n != 1:
        raise SystemExit(f"expected exactly one occurrence, found {n}: {old[:70]!r}")
    code = code.replace(old, new)

if __name__ == "__main__":
    ns = {"__name__": "__main__", "__file__": SRC}
    exec(compile(code, SRC + " [R24D-3 patched]", "exec"), ns)
