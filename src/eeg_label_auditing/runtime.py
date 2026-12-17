"""Process settings shared by the command-line workflows (no science here)."""

from __future__ import annotations

import os
import resource
import time

BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def single_thread_blas() -> None:
    """One BLAS thread per process (the classical workflows parallelise over participants). Call before numpy loads."""
    for v in BLAS_VARS:
        os.environ.setdefault(v, "1")


# Warnings that are expected in these workflows and carry no information about a result. Everything else is shown.
KNOWN_HARMLESS_WARNINGS = (
    # NumPy/SciPy on undefined statistics (zero variance, too few refits, empty arms): the code records them as NaN
    ("RuntimeWarning", r"(Mean of empty slice|invalid value encountered|Degrees of freedom <= 0|divide by zero encountered"
                       r"|Precision loss occurred in moment calculation)"),
    # scikit-learn calling the L-BFGS-B solver with options that SciPy 1.16 deprecates (no effect on the fit)
    ("DeprecationWarning", r".*The `disp` and `iprint` options of the L-BFGS-B solver are deprecated"),
    # the TS+MLP decoder runs a fixed 100 epochs by design (no convergence criterion)
    ("ConvergenceWarning", r".*"),
)


def quiet_known_warnings() -> None:
    """Silence only KNOWN_HARMLESS_WARNINGS (replaces the blanket filter of the original analysis code; no effect on
    any computed value). Other warnings, including MNE reader messages, are shown."""
    import warnings

    for cat, msg in KNOWN_HARMLESS_WARNINGS:
        if cat == "ConvergenceWarning":
            try:
                from sklearn.exceptions import ConvergenceWarning
            except ImportError:                      # scikit-learn absent: nothing to silence
                continue
            warnings.filterwarnings("ignore", message=msg, category=ConvergenceWarning)
        else:
            warnings.filterwarnings("ignore", message=msg, category={"RuntimeWarning": RuntimeWarning,
                                                                      "DeprecationWarning": DeprecationWarning}[cat])


def be_nice(increment: int = 10) -> None:
    """Lower the scheduling priority of this process (shared machines)."""
    try:
        os.nice(increment)
    except OSError:
        pass


class Clock:
    def __init__(self) -> None:
        self.t0, self.c0 = time.time(), time.process_time()

    def read(self) -> dict:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {"wall_seconds": time.time() - self.t0, "cpu_seconds": time.process_time() - self.c0,
                "peak_rss_mib_self": ru.ru_maxrss / 1024.0}
