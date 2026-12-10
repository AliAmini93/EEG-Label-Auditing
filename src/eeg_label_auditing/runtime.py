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
