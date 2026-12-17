"""Command wrappers: refits-deap (segment-level protocol) and refits-copies (natural exact copies)."""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import copies, numerics, runtime, segment, units
from ..data import deap


def _deap_job(a):
    pid, src, task, out = a
    x, y = deap.load_participant(src, pid, task)
    units.atomic_savez(units.unit_path(out, pid), **segment.bandpower_unit(x, y, pid))
    return pid


def run_deap(a) -> int:
    out = Path(a.out)
    units.lock_params(out, {"workflow": "refits-deap", "task": a.task, "decoders": a.decoders,
                            "epochs": a.epochs if a.decoders == "networks" else None,
                            **({"numerics": a.numerics} if a.decoders == "networks" else {})})
    ids = [p for p in deap.PARTICIPANTS[:a.limit or None] if not units.unit_path(out, p).exists()]
    clock = runtime.Clock()
    if a.decoders == "bandpower":
        with Pool(min(a.workers, max(1, len(ids))), initializer=runtime.be_nice) as pool:
            for i, _ in enumerate(pool.imap_unordered(_deap_job, [(p, a.data, a.task, str(out)) for p in ids]), 1):
                print(f"unit {i}/{len(ids)} done", flush=True)
    else:
        if a.task != "valence":
            raise SystemExit("the network refits were run on valence only")
        torch, dev, nrec = numerics.setup(a)
        for i, pid in enumerate(ids, 1):
            x, y = deap.load_participant(a.data, pid, a.task)
            units.atomic_savez(units.unit_path(out, pid), **segment.network_unit(x, y, pid, dev, a.epochs))
            print(f"unit {i}/{len(ids)} done", flush=True)
        nrec["group_layouts"] = {"max_group": segment.NET_MAX_GROUP, "note": "groups of NET_MAX_GROUP (fold, refit) models "
                                 "per route; members padded to equal row counts with streams [1953, participant, route, start]"}
    units.atomic_json(out / f"RUN_RECEIPT_{int(time.time())}.json", {"workflow": "refits-deap", "task": a.task,
                                                                       "decoders": a.decoders, "units": len(ids), **clock.read(),
                                                                       **(nrec if a.decoders == "networks" else {})})
    return 0


def run_copies(a) -> int:
    """Store layout: instances.npz (participant, label in {1, 2}, waveform: global waveform index per row) and
    covs.npy (one 8-30 Hz covariance per distinct waveform, indexed by the global waveform index)."""
    store, out = Path(a.store), Path(a.out)
    for f in ("instances.npz", "covs.npy"):
        if not (store / f).exists():
            raise FileNotFoundError(f"{f} not in the store folder")
    units.lock_params(out, {"workflow": "refits-copies"})
    ins = np.load(store / "instances.npz", allow_pickle=False)
    ids = [int(i) for i in np.unique(ins["participant"])][:a.limit or None]
    covs_all = np.load(store / "covs.npy", mmap_mode="r")
    clock = runtime.Clock()
    for i, pid in enumerate(ids, 1):
        if units.unit_path(out, pid).exists():
            continue
        rows = np.flatnonzero(ins["participant"] == pid)
        uniq, wave = np.unique(ins["waveform"][rows], return_inverse=True)
        y = (ins["label"][rows] - 1).astype(np.int64)
        covs = np.asarray(covs_all[uniq], dtype=np.float64)[wave]
        units.atomic_savez(units.unit_path(out, pid), **copies.unit(covs, y, wave, pid))
        print(f"unit {i}/{len(ids)} done", flush=True)
    units.atomic_json(out / f"RUN_RECEIPT_{int(time.time())}.json", {"workflow": "refits-copies", "units": len(ids), **clock.read()})
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("refits-deap", help="own-label refits, DEAP segment-level protocol", description=segment.__doc__, formatter_class=fmt)
    p.add_argument("--data", required=True, help="folder with DEAP data_preprocessed_python/sNN.dat")
    p.add_argument("--task", choices=tuple(deap.TASKS), default="valence")
    p.add_argument("--decoders", choices=("bandpower", "networks"), default="bandpower")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=100)
    numerics.add_arguments(p)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run_deap)
    p = sub.add_parser("refits-copies", help="own-label refits on natural exact copies (HS-Stroke layout)",
                       description=copies.__doc__ + "\n" + run_copies.__doc__, formatter_class=fmt)
    p.add_argument("--store", required=True, help="folder with instances.npz and covs.npy")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run_copies)
