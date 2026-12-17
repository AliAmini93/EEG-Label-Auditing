"""Command-line entry point: python -m eeg_label_auditing <command> --help."""

from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                      # one BLAS thread per process; workflows parallelise over participants

import argparse  # noqa: E402

from . import __version__  # noqa: E402
from .numerics import NumericsError  # noqa: E402
from .workflows import (cancellation, data_stores, deap_decomposition, displays, external_recipe, integrity, interval,  # noqa: E402
                        label_free, matched_analyse, matched_classical, matched_network, neighbour, numerics_orchestration,
                        numerics_probe, pilot, recovery_studies, refits, segment_copies, sensitivity, synthetic, thinning)

MODULES = (synthetic, interval, data_stores, integrity, refits, segment_copies, matched_classical, matched_network, matched_analyse,
           recovery_studies, cancellation, pilot, neighbour, label_free, external_recipe, sensitivity, displays, numerics_probe,
           numerics_orchestration, deap_decomposition, thinning)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eeg_label_auditing", description=__doc__.split("\n")[0] +
                                " See docs/WORKFLOWS.md for the order of commands per analysis.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    for m in MODULES:
        m.add_parser(sub)
    return p


def main(argv=None) -> int:
    p = parser()
    a = p.parse_args(argv)
    if not getattr(a, "func", None):
        p.print_help()
        return 2
    try:
        return int(a.func(a) or 0)
    except FileNotFoundError as e:
        print(f"error: missing input: {e}", file=sys.stderr)
        return 3
    except KeyError as e:
        print(f"error: missing key or participant: {e}", file=sys.stderr)
        return 3
    except NumericsError as e:
        print(f"error: numerical profile or device: {e}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
