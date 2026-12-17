"""compare-stores, integrity-raw and integrity-units: local-only integrity checks (counts only in default output).

compare-stores   integrity comparison of two window stores of the same cohort (for example a rebuild against an
                 earlier build), by tolerance tier, with counts only (no identifiers, no digests, no paths).
integrity-raw    local-only raw-file SHA-256 verification, duplicate-window screening (exact and standardized SHA-1),
                 and header/cue/bounds cross-checks for Dreyer2023 GDF trees. Digests are never printed or written to
                 `--out`; pass `--private-digests PATH` to save them separately (mode 0600, keep strictly private).
integrity-units  local-only re-derivation of `y`, `rec_run`, `flip`, `dose`, `<route>__fold`, and `<route>__trial`
                 for stored unit directories against a window store's `meta.npz` and `designs.py` streams.

Per window (`compare-stores`): EEG T0 bitwise equal; T1 largest |difference| <= 1e-4 (store units) and, per channel,
largest |difference| / largest |earlier value| <= 1e-5; T2 otherwise. Covariance T0 bitwise equal; T1 relative Frobenius
difference <= 1e-6; T2 otherwise. Both stores must hold the same meta fields, and every meta array must be equal.
Pass: >= 99.9 % of windows T0 or T1 in each store, and equal meta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import designs as ds
from .. import gdf, runtime, units
from ..data import dreyer2023, stores

PASS_SHARE = 0.999

DREYER_UNIT_PRESETS: dict[str, tuple[tuple[str, ...], str, tuple | None]] = {
    "c1_classical": (("G500", "W500", "G1000", "W1000", "G2000", "N2000", "Sin", "Sout"), "v2", ((0.05, 20), (0.1, 10), (0.5, 4))),
    "c1_mlp": (("G500", "W500"), "v2", ((0.05, 20), (0.5, 4))),
    "net_s0": (("G500", "W500"), "v2", ((0.05, 10), (0.5, 2))),
    "net_s0_x": (("G1000", "W1000", "G2000", "N2000"), "v2", ((0.05, 10), (0.5, 2))),
    "net_s1000": (("G500", "W500"), "v2", ((0.05, 10), (0.5, 2))),
    "f1": (("G500", "W500"), "f1", None),
    "f3": (("G500",), "f3", None),
    "f4": (("G2000", "N2000"), "f4", None),
}


def tiers_eeg(new: np.ndarray, old: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per window tier (0, 1, 2); new/old (trials, windows, channels, samples)."""
    old64, new64 = old.astype(np.float64), new.astype(np.float64)
    d = np.abs(new64 - old64)
    t0 = np.all(new == old, axis=(2, 3))
    scale = np.maximum(np.abs(old64).max(axis=3), 1e-12)
    rel = (d.max(axis=3) / scale).max(axis=2)
    t1 = (d.max(axis=(2, 3)) <= 1e-4) & (rel <= 1e-5)
    return np.where(t0, 0, np.where(t1, 1, 2)), d.max(axis=(2, 3)), rel


def tiers_cov(new: np.ndarray, old: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t0 = np.all(new == old, axis=(2, 3))
    rel = np.linalg.norm(new - old, axis=(2, 3)) / np.maximum(np.linalg.norm(old, axis=(2, 3)), 1e-300)
    return np.where(t0, 0, np.where(rel <= 1e-6, 1, 2)), rel


def _block(name: str, t: np.ndarray, extra: dict) -> dict:
    n = int(t.size)
    c = {k: int((t == k).sum()) for k in (0, 1, 2)}
    share = (c[0] + c[1]) / max(n, 1)
    return {"windows": n, "T0": c[0], "T1": c[1], "T2": c[2], "share_T0_or_T1": share, "pass": bool(n > 0 and share >= PASS_SHARE),
            **extra}


def compare(new_dir: str | Path, old_dir: str | Path, chunk: int = 2000) -> dict:
    new_dir, old_dir = Path(new_dir), Path(old_dir)
    mn, mo = np.load(new_dir / stores.META, allow_pickle=False), np.load(old_dir / stores.META, allow_pickle=False)
    shared = sorted(set(mn.files) & set(mo.files))
    only = sorted(set(mn.files) ^ set(mo.files))                    # a field present in one store only fails the meta check
    meta_equal = {k: bool(mn[k].shape == mo[k].shape and np.array_equal(mn[k], mo[k])) for k in shared}
    out = {"meta_fields_compared": shared, "meta_fields_in_one_store_only": only, "meta_equal": meta_equal,
           "meta_pass": bool(shared) and not only and all(meta_equal.values()), "stores": {}}
    for kind, fname in (("covs", stores.COVS), ("eeg", stores.EEG)):
        if not ((new_dir / fname).exists() and (old_dir / fname).exists()):
            out["stores"][kind] = "not present in both stores"
            continue
        a, b = np.load(new_dir / fname, mmap_mode="r"), np.load(old_dir / fname, mmap_mode="r")
        if a.shape != b.shape:
            out["stores"][kind] = {"pass": False, "shape_equal": False}
            continue
        if a.ndim == 3:                                            # one window per trial (c3 layout): add the window axis
            a, b = a[:, None], b[:, None]
        ts, worst = [], [0.0, 0.0]
        for i in range(0, a.shape[0], chunk):
            x, y = np.asarray(a[i:i + chunk]), np.asarray(b[i:i + chunk])
            if kind == "covs":
                t, rel = tiers_cov(x, y)
                worst[0] = max(worst[0], float(rel.max()))
            else:
                t, mabs, rel = tiers_eeg(x, y)
                worst = [max(worst[0], float(mabs.max())), max(worst[1], float(rel.max()))]
            ts.append(t.ravel())
        t = np.concatenate(ts)
        extra = ({"max_relative_frobenius": worst[0]} if kind == "covs"
                 else {"max_abs_difference": worst[0], "max_relative_difference": worst[1]})
        out["stores"][kind] = _block(kind, t, extra)
    blocks = [v for v in out["stores"].values() if isinstance(v, dict)]
    out["pass"] = bool(out["meta_pass"] and blocks and all(v.get("pass") for v in blocks))
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _window_hashes(x: np.ndarray, cues: list[tuple[int, int]]) -> tuple[list[str], list[str]]:
    exact, norm = [], []
    span = 2 * dreyer2023.WLEN
    for onset, _ in cues:
        w = x[:, onset:onset + span]
        exact.append(hashlib.sha1(np.ascontiguousarray(w).tobytes()).hexdigest())
        z = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-12)
        norm.append(hashlib.sha1(np.round(z, 6).tobytes()).hexdigest())
    return exact, norm


def _raw_participant(args) -> dict:
    n, pid_str, runs, expected_sha = args
    import mne

    runtime.be_nice()
    out: dict = {"n": n, "pid_str": pid_str, "runs": {}, "event_offsets": Counter(),
                 "min_cue_gap": None, "min_cue_to_end": None, "min_cue_from_start": None, "oob": 0}
    for r in dreyer2023.RUNS:
        path = Path(runs[r])
        dig = _sha256_file(path)
        info: dict = {"sha256": dig}
        if expected_sha is not None and r in expected_sha:
            info["sha_ok"] = dig == expected_sha[r]
        hdr = gdf.parse(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw = mne.io.read_raw_gdf(path, preload=True, verbose="ERROR")
        names = list(raw.ch_names)
        info["names_equal_parser"] = names == hdr["labels"]
        info["fs_ok"] = raw.info["sfreq"] == dreyer2023.FS and bool(np.all(hdr["fs"] == dreyer2023.FS))
        info["trailing_ok"] = bool(hdr["trailing_bytes_ok"])
        missing = [c for c in dreyer2023.CHANNELS if c not in names]
        info["channels_present"] = not missing
        idx = [names.index(c) for c in dreyer2023.CHANNELS] if not missing else []
        info["mne_unit_volt"] = bool(idx) and all(raw.info["chs"][i]["unit"] == 107 for i in idx)
        info["all_names"] = tuple(names)
        x = raw.get_data(picks=idx) * 1e6 if idx else None
        ev_m = sorted((int(round(o * dreyer2023.FS)), str(d)) for o, d in zip(raw.annotations.onset, raw.annotations.description))
        ev_o = sorted((int(p), str(int(t))) for p, t in zip(hdr["event_pos_stored"], hdr["event_type"]))
        if len(ev_m) == len(ev_o):
            for (sm, dm), (so, do) in zip(ev_m, ev_o):
                out["event_offsets"][(so - sm) if dm == do else "type_mismatch"] += 1
        cues_p = sorted((int(p) - 1, dreyer2023.CUE_LABEL[int(t)]) for p, t in zip(hdr["event_pos_stored"], hdr["event_type"])
                        if int(t) in dreyer2023.CUE_LABEL)
        cues_m = [(s, dreyer2023.CUE_LABEL[int(d)]) for s, d in ev_m if d in ("769", "770")]
        info["cues_equal_parser_mne"] = cues_p == cues_m
        info["n_cues"] = len(cues_m)
        info["end_of_run_event"] = any(d == "800" for _, d in ev_m)
        if x is not None and cues_m:
            info["hash_exact"], info["hash_norm"] = _window_hashes(x, cues_m)
            onsets = np.array([s for s, _ in cues_m], dtype=np.int64)
            gaps = np.diff(onsets)
            if gaps.size:
                gmin = int(gaps.min())
                out["min_cue_gap"] = gmin if out["min_cue_gap"] is None else min(out["min_cue_gap"], gmin)
            cte = int(raw.n_times - onsets.max())
            out["min_cue_to_end"] = cte if out["min_cue_to_end"] is None else min(out["min_cue_to_end"], cte)
            cfs = int(onsets.min())
            out["min_cue_from_start"] = cfs if out["min_cue_from_start"] is None else min(out["min_cue_from_start"], cfs)
            for s, _ in cues_m:
                if s + dreyer2023.OFFSETS[-1] + dreyer2023.WLEN > raw.n_times:
                    out["oob"] += 1
        out["runs"][r] = info
    return out


def inspect_raw(
    signals_dir: str | Path,
    *,
    expected_sha256: dict[str, str] | None = None,
    recorded_eligible: list[int] | None = None,
    workers: int = 2,
    private_digests_path: str | Path | None = None,
) -> dict:
    """Run local-only E4-0..E4-4 checks on a Dreyer2023 Signals folder. Returns non-identifying counts/booleans only."""
    files = dreyer2023.enumerate_gdf(signals_dir)
    if not files:
        raise FileNotFoundError(f"no GDF files under {signals_dir} (expected 'DATA */*/*.gdf')")
    n_gdf = sum(len(v["runs"]) for v in files.values())
    complete = sorted(n for n, v in files.items() if all(r in v["runs"] for r in dreyer2023.RUNS))
    incomplete = sorted(n for n in files if n not in complete)
    rec_set = set(int(x) for x in recorded_eligible) if recorded_eligible is not None else None

    jobs = []
    for n in complete:
        pid_str = files[n]["id"]
        exp = None
        if expected_sha256 is not None:
            exp = {r: expected_sha256[f"{pid_str}_{r}"] for r in dreyer2023.RUNS if f"{pid_str}_{r}" in expected_sha256}
        jobs.append((n, pid_str, {r: str(files[n]["runs"][r]) for r in dreyer2023.RUNS}, exp))

    res: dict[int, dict] = {}
    with Pool(min(max(1, workers), max(1, len(jobs))), initializer=runtime.be_nice) as pool:
        for i, item in enumerate(pool.imap_unordered(_raw_participant, jobs), 1):
            res[item["n"]] = item
            if i % 20 == 0 or i == len(jobs):
                print(f"raw participant {i}/{len(jobs)} checked", flush=True)

    if private_digests_path is not None:
        pdig = Path(private_digests_path)
        dig_map = {f"{res[n]['pid_str']}_{r}": res[n]["runs"][r]["sha256"] for n in complete for r in dreyer2023.RUNS}
        units.atomic_json(pdig, dig_map)
        try:
            os.chmod(pdig, 0o600)
        except OSError:
            pass

    truncated = sorted(n for n in complete if any(res[n]["runs"][r]["n_cues"] < dreyer2023.MIN_CUES for r in dreyer2023.RUNS))
    run_ex, run_nm = defaultdict(list), defaultdict(list)
    win_ex, win_nm = defaultdict(set), defaultdict(set)
    for n in complete:
        for r in dreyer2023.RUNS:
            inf = res[n]["runs"][r]
            if "hash_exact" not in inf:
                continue
            run_ex[tuple(inf["hash_exact"])].append(n)
            run_nm[tuple(inf["hash_norm"])].append(n)
            for h in inf["hash_exact"]:
                win_ex[h].add(n)
            for h in inf["hash_norm"]:
                win_nm[h].add(n)
    dup_cross = [v for v in run_nm.values() if len(set(v)) > 1]
    dup_within = [v for v in run_nm.values() if len(v) > 1 and len(set(v)) == 1]
    dup_parts = sorted({n for v in dup_cross for n in v})
    derived = sorted(set(complete) - set(truncated) - set(dup_parts))

    target_parts = sorted(rec_set & set(complete)) if rec_set is not None else derived
    target_runs = [(n, r) for n in target_parts for r in dreyer2023.RUNS]
    order_ok = sum(1 for n in target_parts if len({res[n]["runs"][r]["all_names"] for r in dreyer2023.RUNS}) == 1)
    offsets = Counter()
    for n in complete:
        offsets.update(res[n]["event_offsets"])

    sha_stage: dict
    if expected_sha256 is not None:
        checked_n = sum(1 for n, r in target_runs if "sha_ok" in res[n]["runs"][r])
        matched_n = sum(int(res[n]["runs"][r].get("sha_ok", False)) for n, r in target_runs)
        sha_stage = {"files_expected": len(target_runs), "files_in_reference_table": checked_n,
                     "files_matching_table": matched_n, "pass": matched_n == len(target_runs)}
    else:
        sha_stage = {"files_hashed": len(complete) * len(dreyer2023.RUNS), "reference_table_supplied": False, "pass": True}

    elig_stage = {
        "gdf_files_found": n_gdf,
        "participants_with_any_file": len(files),
        "participants_with_six_runs": len(complete),
        "participants_missing_runs": len(incomplete),
        "runs_with_fewer_than_40_cues": sum(1 for n in complete for r in dreyer2023.RUNS if res[n]["runs"][r]["n_cues"] < dreyer2023.MIN_CUES),
        "participants_with_truncated_run": len(truncated),
        "cross_participant_duplicate_runs_exact_hash": sum(1 for v in run_ex.values() if len(set(v)) > 1),
        "cross_participant_duplicate_runs_standardized_hash": len(dup_cross),
        "within_participant_duplicate_runs": len(dup_within),
        "cross_participant_duplicate_windows_exact": sum(1 for v in win_ex.values() if len(v) > 1),
        "cross_participant_duplicate_windows_standardized": sum(1 for v in win_nm.values() if len(v) > 1),
        "participants_in_duplicate_runs": len(dup_parts),
        "derived_eligible": len(derived),
        "truncated_runs_lack_end_of_run_event": all(
            not res[n]["runs"][r]["end_of_run_event"] for n in truncated for r in dreyer2023.RUNS if res[n]["runs"][r]["n_cues"] < dreyer2023.MIN_CUES
        ),
    }
    if rec_set is not None:
        rec_sorted = sorted(rec_set)
        elig_stage["recorded_eligible"] = len(rec_sorted)
        elig_stage["derived_equals_recorded"] = derived == rec_sorted
        elig_stage["pass"] = derived == rec_sorted
    else:
        elig_stage["pass"] = True

    ch_stage = {
        "runs": len(target_runs),
        "analysis_channels_present": sum(res[n]["runs"][r]["channels_present"] for n, r in target_runs),
        "names_mne_equal_parser": sum(res[n]["runs"][r]["names_equal_parser"] for n, r in target_runs),
        "participants_with_identical_channel_order_across_runs": order_ok,
        "fs_512_both_readers": sum(res[n]["runs"][r]["fs_ok"] for n, r in target_runs),
        "no_trailing_bytes_after_event_table": sum(res[n]["runs"][r]["trailing_ok"] for n, r in target_runs),
        "mne_returns_si_volts": sum(res[n]["runs"][r]["mne_unit_volt"] for n, r in target_runs),
    }
    ch_stage["pass"] = (
        all(ch_stage[k] == len(target_runs) for k in ("analysis_channels_present", "names_mne_equal_parser", "fs_512_both_readers", "mne_returns_si_volts"))
        and order_ok == len(target_parts)
    )

    cues_stage = {
        "runs": len(target_runs),
        "runs_cues_equal_parser_mne": sum(res[n]["runs"][r]["cues_equal_parser_mne"] for n, r in target_runs),
        "runs_with_40_cues": sum(res[n]["runs"][r]["n_cues"] == dreyer2023.MIN_CUES for n, r in target_runs),
        "event_position_offset_parser_minus_mne": {str(k): int(v) for k, v in offsets.items()},
    }
    cues_stage["pass"] = (
        set(offsets) == {1}
        and cues_stage["runs_cues_equal_parser_mne"] == len(target_runs)
        and cues_stage["runs_with_40_cues"] == len(target_runs)
    )

    gaps = [res[n]["min_cue_gap"] for n in target_parts if res[n]["min_cue_gap"] is not None]
    to_end = [res[n]["min_cue_to_end"] for n in target_parts if res[n]["min_cue_to_end"] is not None]
    from_start = [res[n]["min_cue_from_start"] for n in target_parts if res[n]["min_cue_from_start"] is not None]
    oob = sum(res[n]["oob"] for n in target_parts)
    span_end = dreyer2023.OFFSETS[-1] + dreyer2023.WLEN
    bounds_stage = {
        "windows_outside_recording": oob,
        "min_inter_cue_interval_s": min(gaps) / dreyer2023.FS if gaps else None,
        "min_cue_to_run_end_s": min(to_end) / dreyer2023.FS if to_end else None,
        "min_cue_from_run_start_s": min(from_start) / dreyer2023.FS if from_start else None,
        "pass": bool(gaps and to_end and oob == 0 and min(gaps) > span_end and min(to_end) >= span_end),
    }

    overall = all(s["pass"] for s in (sha_stage, elig_stage, ch_stage, cues_stage, bounds_stage))
    return {
        "workflow": "integrity-raw",
        "private_digests_written": private_digests_path is not None,
        "stages": {
            "E4-0_raw_sha256": sha_stage,
            "E4-1_eligibility": elig_stage,
            "E4-2_channels_units": ch_stage,
            "E4-3_cues_labels": cues_stage,
            "E4-4_bounds": bounds_stage,
        },
        "pass": overall,
    }


def _parse_refits_spec(spec: str) -> tuple[tuple[float, int], ...]:
    if not spec.strip():
        return ds.BERNOULLI_V2
    out = []
    for part in spec.split(","):
        q_s, k_s = part.split(":", 1)
        out.append((float(q_s), int(k_s)))
    return tuple(out)


def verify_units(
    meta_path: str | Path,
    unit_dir: str | Path,
    pipelines: tuple[str, ...],
    scheme: str = "v2",
    runs: tuple[tuple[float, int], ...] | None = None,
) -> dict:
    """Re-derive y, rec_run, flip, dose, fold, and trial for every unit in unit_dir against meta_path (counts only)."""
    with np.load(Path(meta_path), allow_pickle=False) as meta:
        idf = stores.id_field(meta)
        ref_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for pid in np.unique(meta[idf]):
            rows = np.flatnonzero(meta[idf] == pid)
            y_ref = (meta["label"][rows] - 1).astype(np.int64)
            rr_ref = np.unique(meta["run"][rows], return_inverse=True)[1].astype(np.int64)
            ref_map[int(pid)] = (y_ref, rr_ref)

    files = units.unit_files([str(unit_dir)])
    c: Counter = Counter()
    for f in files:
        pid = units.participant_of(f)
        c["units"] += 1
        if pid not in ref_map:
            c["participant_not_in_meta"] += 1
            continue
        y_ref, rr_ref = ref_map[pid]
        with np.load(f, allow_pickle=False) as z:
            y = z["y"].astype(np.int64)
            rr = z["rec_run"].astype(np.int64)
            c["y_equal"] += int(np.array_equal(y, y_ref))
            c["rec_run_equal"] += int(np.array_equal(rr, rr_ref))
            if scheme == "v2":
                fl, dose = ds.stored_layout_flips(y_ref.size, pid, runs or ds.BERNOULLI_V2)
                c["flip_equal"] += int("flip" in z.files and np.array_equal(z["flip"].astype(bool), fl))
                c["dose_equal"] += int("dose" in z.files and np.array_equal(z["dose"], dose))
            elif scheme == "f1":
                fl, dose = ds.f1_flips(y_ref.size, pid)
                c["flip_equal"] += int("flip" in z.files and np.array_equal(z["flip"].astype(bool), fl))
                c["dose_equal"] += int("dose" in z.files and np.array_equal(z["dose"], dose))
            elif scheme == "f3":
                fl, dose = ds.f3_flips(y_ref, pid)
                c["flip_equal"] += int("flip" in z.files and np.array_equal(z["flip"].astype(bool), fl))
                c["dose_equal"] += int("dose" in z.files and np.array_equal(z["dose"], dose))
            elif scheme == "f4":
                fl, dose, mode = ds.f4_flips(y_ref, pid)
                c["flip_equal"] += int("flip" in z.files and np.array_equal(z["flip"].astype(bool), fl))
                c["dose_equal"] += int("dose" in z.files and np.allclose(z["dose"], dose))
                c["flip_mode_equal"] += int("flip_mode" in z.files and np.array_equal(z["flip_mode"].astype(np.int64), mode))
            else:
                raise ValueError(f"unknown scheme {scheme!r}")
            for tag in pipelines:
                trial, _, fold = ds.folds(tag, y_ref, rr_ref, pid)
                c[f"{tag}_fold_equal"] += int(f"{tag}__fold" in z.files and np.array_equal(z[f"{tag}__fold"].astype(np.int64), fold))
                c[f"{tag}_trial_equal"] += int(f"{tag}__trial" in z.files and np.array_equal(z[f"{tag}__trial"].astype(np.int64), trial))
    d = dict(c)
    d["all_equal"] = bool(c["units"] > 0 and c["participant_not_in_meta"] == 0 and all(v == c["units"] for k, v in c.items() if k.endswith("_equal")))
    return d


def run(a) -> int:
    res = compare(a.new, a.old)
    units.atomic_json(a.out, res)
    s = "; ".join(f"{k}: T0 {v['T0']}, T1 {v['T1']}, T2 {v['T2']}" for k, v in res["stores"].items() if isinstance(v, dict) and "T0" in v)
    print(f"meta equal: {res['meta_pass']}; {s}; pass: {res['pass']}")
    return 0 if res["pass"] else 5


def run_raw(a) -> int:
    expected_sha = None
    recorded_elig = None
    if a.sha256_json:
        obj = json.loads(Path(a.sha256_json).read_text(encoding="utf-8"))
        expected_sha = obj.get("raw_sha256", obj)
        if recorded_elig is None and "eligible" in obj:
            recorded_elig = obj["eligible"]
    if a.eligible:
        recorded_elig = json.loads(Path(a.eligible).read_text(encoding="utf-8"))["eligible"]
    res = inspect_raw(a.data, expected_sha256=expected_sha, recorded_eligible=recorded_elig,
                      workers=a.workers, private_digests_path=a.private_digests)
    units.atomic_json(a.out, res)
    print(f"integrity-raw pass: {res['pass']} " + json.dumps({k: v["pass"] for k, v in res["stages"].items()}))
    return 0 if res["pass"] else 5


def run_units(a) -> int:
    meta = Path(a.meta)
    if meta.is_dir():
        meta = meta / stores.META
    if not meta.is_file():
        raise FileNotFoundError(str(meta))
    out_stores = {}
    for spec in a.store:
        parts = spec.split(":", 2)
        if len(parts) < 2:
            raise SystemExit(f"--store {spec!r}: expected LABEL:DIR[:PRESET]")
        label, udir = parts[0], parts[1]
        if len(parts) == 3 and parts[2]:
            preset = parts[2]
            if preset not in DREYER_UNIT_PRESETS:
                raise SystemExit(f"unknown preset {preset!r}; choose from {', '.join(sorted(DREYER_UNIT_PRESETS))}")
            pipes, scheme, runs = DREYER_UNIT_PRESETS[preset]
        else:
            if not a.pipelines:
                raise SystemExit("--pipelines is required when no :PRESET is given in --store")
            pipes = tuple(p.strip() for p in a.pipelines.split(",") if p.strip())
            scheme = a.scheme
            runs = _parse_refits_spec(a.refits) if scheme == "v2" else None
        out_stores[label] = verify_units(meta, udir, pipes, scheme=scheme, runs=runs)
    res = {"workflow": "integrity-units", "stores": out_stores, "pass": bool(out_stores) and all(v["all_equal"] for v in out_stores.values())}
    units.atomic_json(a.out, res)
    print(f"integrity-units pass: {res['pass']} ({sum(v['all_equal'] for v in out_stores.values())}/{len(out_stores)} stores equal)")
    return 0 if res["pass"] else 5


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("compare-stores", help="integrity: compare two window stores by tolerance tier (counts only)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--new", required=True, help="rebuilt store")
    p.add_argument("--old", required=True, help="earlier store")
    p.add_argument("--out", required=True, help="output JSON (counts, tiers, booleans)")
    p.set_defaults(func=run)

    p = sub.add_parser("integrity-raw", help="local-only raw-file SHA-256, duplicate-window and cue checks (Dreyer2023)",
                       description="Checks raw GDF digests and duplicate windows in memory; writes counts only to --out.",
                       formatter_class=fmt)
    p.add_argument("--data", required=True, help="Dreyer2023 'BCI Database/Signals' folder")
    p.add_argument("--sha256-json", default=None, help="optional JSON mapping '<ID>_R<k>' -> SHA-256 (or holding 'raw_sha256')")
    p.add_argument("--eligible", default=None, help="optional JSON with 'eligible' participant list")
    p.add_argument("--private-digests", default=None, help="optional private output path for file SHA-256 map (mode 0600, keep outside Git)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", required=True, help="output JSON (non-identifying counts, booleans, pass status)")
    p.set_defaults(func=run_raw)

    p = sub.add_parser("integrity-units", help="local-only E4-8/9 re-derivation of unit y/rec_run/flip/dose/fold/trial arrays",
                       description="Re-derives unit design arrays from meta.npz and designs.py streams; writes counts only.",
                       formatter_class=fmt)
    p.add_argument("--meta", required=True, help="store folder or meta.npz")
    p.add_argument("--store", nargs="+", required=True, metavar="LABEL:DIR[:PRESET]",
                   help=f"unit directory specs; presets: {', '.join(sorted(DREYER_UNIT_PRESETS))}")
    p.add_argument("--pipelines", default=None, help="comma-separated routes (when no preset is given)")
    p.add_argument("--scheme", choices=("v2", "f1", "f3", "f4"), default="v2")
    p.add_argument("--refits", default="0.05:20,0.1:10,0.5:4", help="refit layout for scheme=v2")
    p.add_argument("--out", required=True, help="output JSON (non-identifying counts and booleans)")
    p.set_defaults(func=run_units)
