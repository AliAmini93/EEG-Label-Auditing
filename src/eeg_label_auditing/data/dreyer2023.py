"""Dreyer2023 (Dreyer et al. 2023, Zenodo record 8089820, CC BY 4.0): GDF reading, eligibility and window store.

Expected input: the record's "BCI Database/Signals" folder with DATA A/B/C sub-folders (<group><n>/<group><n>_R<k>_
{acquisition|onlineT}.gdf). Six runs per participant, cues 769 (left hand, label 1) and 770 (right hand, label 2).
Eligibility: all six runs present; no run with fewer than 40 cues; no run whose standardized signal equals a run of
another participant (checked in memory; nothing is written). Windows: 20 sensorimotor channels in microvolts, five 2-s
windows starting 0-2 s after the cue at 512 Hz, each filtered from its own first sample (windowing.py).
"""

from __future__ import annotations

import hashlib
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import gdf, windowing

FS, WLEN = 512, 1024
OFFSETS = (0, 256, 512, 768, 1024)
CHANNELS = ("FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6")
RUNS = ("R1", "R2", "R3", "R4", "R5", "R6")
CUE_LABEL = {769: 1, 770: 2}
MIN_CUES = 40
NAME = re.compile(r"^([ABC])(\d+)_(R\d)_(acquisition|onlineT)\.gdf$")


def enumerate_gdf(signals_dir: str | Path) -> dict[int, dict]:
    """participant number -> {'id': producer id, 'runs': {run: path}}."""
    out: dict[int, dict] = {}
    for p in sorted(Path(signals_dir).glob("DATA */*/*.gdf")):
        m = NAME.match(p.name)
        if not m or p.parent.name != f"{m.group(1)}{m.group(2)}" or p.parent.parent.name != f"DATA {m.group(1)}":
            continue
        d = out.setdefault(int(m.group(2)), {"id": f"{m.group(1)}{m.group(2)}", "runs": {}})
        d["runs"][m.group(3)] = p
    return out


def read_run(path: str | Path) -> dict:
    """20 analysis channels (microvolts), cue table (0-based onset, label) and reader cross-checks of one run."""
    import mne

    hdr = gdf.parse(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # MNE header notes; the reader is cross-checked below
        raw = mne.io.read_raw_gdf(path, preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    missing = [c for c in CHANNELS if c not in names]
    if missing:
        raise ValueError(f"analysis channels missing: {missing}")
    x = raw.get_data(picks=[names.index(c) for c in CHANNELS]) * 1e6                    # SI volts -> microvolts
    ev = sorted((int(round(o * FS)), str(d)) for o, d in zip(raw.annotations.onset, raw.annotations.description))
    cues = [(s, CUE_LABEL[int(d)]) for s, d in ev if d in ("769", "770")]
    cues_parser = sorted((int(p) - 1, CUE_LABEL[int(t)]) for p, t in zip(hdr["event_pos_stored"], hdr["event_type"])
                         if int(t) in CUE_LABEL)
    checks = {"names_equal_parser": names == hdr["labels"], "fs_ok": raw.info["sfreq"] == FS and bool(np.all(hdr["fs"] == FS)),
              "cues_equal_parser": cues_parser == cues, "trailing_ok": bool(hdr["trailing_bytes_ok"])}
    return {"x": x, "cues": cues, "n_samples": int(raw.n_times), "checks": checks}


def _run_key(x: np.ndarray, cues: list) -> str:
    h = hashlib.sha1()
    for onset, _ in cues:
        w = x[:, onset:onset + 2 * WLEN]
        z = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-12)
        h.update(np.round(z, 6).tobytes())
    return h.hexdigest()


def windows(x: np.ndarray, cues: list) -> tuple[np.ndarray, np.ndarray]:
    eeg, cov = [], []
    for onset, _ in cues:
        segs = [x[:, onset + off:onset + off + WLEN] for off in OFFSETS]
        if any(s.shape[1] != WLEN for s in segs):
            raise ValueError("window outside the recording")
        eeg.append(np.stack([windowing.eeg_window(s, FS) for s in segs]))
        cov.append(np.stack([windowing.cov_window(s, FS) for s in segs]))
    return np.stack(eeg).astype(np.float32), np.stack(cov)


def eligibility(signals_dir: str | Path) -> dict:
    """Eligible participant numbers and exclusion counts (reads every run once; nothing is written)."""
    files = enumerate_gdf(signals_dir)
    if not files:
        raise FileNotFoundError("no GDF files under the data folder (expected 'DATA */*/*.gdf')")
    complete = sorted(n for n, v in files.items() if all(r in v["runs"] for r in RUNS))
    truncated, keys = set(), defaultdict(set)
    checks_failed = 0
    for n in complete:
        for r in RUNS:
            run = read_run(files[n]["runs"][r])
            checks_failed += int(not all(run["checks"].values()))
            if len(run["cues"]) < MIN_CUES:
                truncated.add(n)
            keys[_run_key(run["x"], run["cues"])].add(n)
    dup = sorted({n for v in keys.values() if len(v) > 1 for n in v})
    eligible = sorted(set(complete) - truncated - set(dup))
    return {"eligible": eligible, "participants_with_any_file": len(files), "participants_with_six_runs": len(complete),
            "participants_with_truncated_run": len(truncated), "participants_in_cross_participant_duplicate_runs": len(dup),
            "runs_failing_reader_checks": checks_failed}


def participant_part(signals_dir: str | Path, n: int) -> dict:
    files = enumerate_gdf(signals_dir)[n]["runs"]
    meta, eeg, cov = [], [], []
    for k, r in enumerate(RUNS, start=1):
        run = read_run(files[r])
        if not all(run["checks"].values()):
            raise ValueError(f"participant {n} run {r}: reader cross-check failed {run['checks']}")
        e, c = windows(run["x"], run["cues"])
        eeg.append(e)
        cov.append(c)
        meta.extend((n, k, pos, lab, onset) for pos, (onset, lab) in enumerate(run["cues"]))
    return {"meta": np.asarray(meta, dtype=np.int64), "eeg": np.concatenate(eeg), "covs": np.concatenate(cov)}
