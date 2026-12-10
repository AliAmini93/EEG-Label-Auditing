"""Window stores: meta.npz (participant, run, pos, label in {1, 2}, onset), covs.npy and/or eeg.npy, row-aligned.

Rows are ordered by participant, then recording run, then cue position. Five windows per trial are stored on axis 1:
2-s windows starting 0, 0.5, 1, 1.5 and 2 s after the cue (the routes use subsets of them, designs.PIPELINE_OFFSETS).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

META, COVS, EEG = "meta.npz", "covs.npy", "eeg.npy"


def id_field(meta) -> str:
    keys = meta.files if hasattr(meta, "files") else list(meta)
    return "participant" if "participant" in keys else "subject"


def participants(store: str | Path) -> list[int]:
    m = np.load(Path(store) / META, allow_pickle=False)
    return [int(i) for i in np.unique(m[id_field(m)])]


def load_participant(store: str | Path, pid: int, kind: str = "covs", dtype=np.float64):
    """(true labels in {0, 1}, recording-run index from 0, windows (n_trials, 5, ...)) of one participant."""
    store = Path(store)
    meta = np.load(store / META, allow_pickle=False)
    rows = np.flatnonzero(meta[id_field(meta)] == pid)
    if rows.size == 0:
        raise KeyError(f"participant {pid} is not in the store")
    y = (meta["label"][rows] - 1).astype(np.int64)
    rec_run = np.unique(meta["run"][rows], return_inverse=True)[1].astype(np.int64)
    x = np.asarray(np.load(store / (COVS if kind == "covs" else EEG), mmap_mode="r")[rows, :5], dtype=dtype)
    if set(np.unique(y).tolist()) != {0, 1} or x.shape[1] != 5:
        raise ValueError("unexpected labels or window axis")
    return y, rec_run, x


def assemble(parts: list[dict], out_dir: str | Path, kinds=("covs", "eeg")) -> dict:
    """Concatenate per-participant parts ({'meta': (n, 5) int64 [participant, run, pos, label, onset], 'covs', 'eeg'})."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = np.concatenate([p["meta"] for p in parts])
    for kind in kinds:
        first = parts[0][kind]
        mm = np.lib.format.open_memmap(out_dir / (COVS if kind == "covs" else EEG), mode="w+", dtype=first.dtype,
                                       shape=(meta.shape[0],) + first.shape[1:])
        i = 0
        for p in parts:
            a = p[kind]
            if not np.all(np.isfinite(a)):
                raise FloatingPointError("non-finite window")
            mm[i:i + a.shape[0]] = a
            i += a.shape[0]
        mm.flush()
        del mm
    np.savez(out_dir / META, participant=meta[:, 0], run=meta[:, 1], pos=meta[:, 2], label=meta[:, 3], onset=meta[:, 4])
    return {"trials": int(meta.shape[0]), "participants": int(np.unique(meta[:, 0]).size)}
