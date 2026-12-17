"""R24D-3 helpers shared by the manuscript-facing generators (tables, figures, numerical read-back).

Every generator in this folder reads cohort-level aggregates only (no participant-level record, no EEG, no private
unit). Run from the repository root with the prescribed interpreter, e.g.
  "<fixed interpreter>" -I -B \
      publication/label_auditing_r23_20261209/R24D3/scripts/r24d3_tables.py
"""
import csv
import hashlib
import json
import math
import os

ROOT = os.getcwd()
PKG_REL = "publication/label_auditing_r23_20261209/"
PKG = os.path.join(ROOT, PKG_REL)
MAN = os.path.join(PKG, "manuscript")
OUT = os.path.join(PKG, "R24D3")
if not os.path.isdir(os.path.join(ROOT, PKG_REL, "R24D3")):
    raise SystemExit("run from the repository root")


def rel(path):
    return path if not path.startswith(ROOT) else os.path.relpath(path, ROOT)


def tsv(relpath):
    with open(os.path.join(ROOT, relpath), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def jload(relpath):
    with open(os.path.join(ROOT, relpath), encoding="utf-8") as fh:
        return json.load(fh)


def sha256(relpath):
    with open(os.path.join(ROOT, relpath), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def signed(x, nd=3):
    """LaTeX math with an explicit sign, e.g. $+0.325$; -0 printed as 0 is refused."""
    s = f"{x:+.{nd}f}"
    if float(s) == 0:
        s = s.replace("-", "+")
    return f"${s}$"


def ci(x, lo, hi, nd=3):
    return f"{signed(x, nd)} [{signed(lo, nd)}, {signed(hi, nd)}]"


def pfmt(p):
    """Holm/raw p as in the frozen tables: >= 0.1 two decimals; 0.001-0.1 three decimals; below that 2 s.f."""
    if p >= 0.1:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def write_tex(name, lines, header):
    path = os.path.join(MAN, "tables", name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"% {header}\n")
        for ln in lines:
            fh.write(ln + "\n")
    return path


def write_tsv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def close(a, b, tol):
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)
