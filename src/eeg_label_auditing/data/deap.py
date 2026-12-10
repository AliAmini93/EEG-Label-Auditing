"""DEAP (Koelstra et al. 2012) "data_preprocessed_python" files: restricted reader and trial labels.

DEAP is distributed by its authors under an end-user licence agreement; obtain it from them (docs/DATA_ACCESS.md).
The files are Python-2 pickles of numpy arrays; only numpy array reconstruction is allowed when reading them.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

FS, N_EEG, BASE, SEG, N_SEG = 128, 32, 3 * 128, 128, 60
TASKS = {"valence": 0, "arousal": 1}
PARTICIPANTS = tuple(range(1, 33))


class _Safe(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
          ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_participant(src_dir: str | Path, pid: int, task: str) -> tuple[np.ndarray, np.ndarray]:
    """(x (40 trials, 32 EEG channels, 60 s at 128 Hz after the 3-s baseline), y = rating > 5 for the task)."""
    with open(Path(src_dir) / f"s{pid:02d}.dat", "rb") as fh:
        d = _Safe(fh, encoding="latin1").load()
    x = np.asarray(d["data"][:, :N_EEG, BASE:BASE + SEG * N_SEG], dtype=np.float64)
    y = (np.asarray(d["labels"])[:, TASKS[task]] > 5.0).astype(np.int64)
    return x, y
