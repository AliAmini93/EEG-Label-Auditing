"""HS-Stroke (Lu et al., 2026) natural-copy store builder (`build-store --cohort hsstroke`).

Clean-room implementation of the documented HS-Stroke preprocessing and deduplication specification:
  * Input layout: extracted Figshare version-1 sourcedata tree (`sub-*/ses-*/eeg/*run-<k>_eeg.mat`),
    optionally paired with the corrected version-3 sourcedata tree (`--v3`) for cross-release verification.
  * Each MAT file stores `EEGdata` (11 x 4352 float64, volts, 256 Hz), `EEGdatalabel` (values in {1, 2}),
    and `configuration_channel` with the 11 active sensorimotor channels:
    FC3, FC4, C5, C3, C1, CZ, C2, C4, C6, CP3, CP4.
  * Signals are scaled to microvolts (x 1e6). The motor-imagery interval [9, 13) s (samples 2304:3328) is
    extracted after 4th-order causal Butterworth band-pass filtering with steady-state initial conditions:
      - 8-30 Hz -> OAS-shrunk 11 x 11 covariance (`covs.npy`, float64, indexed by distinct waveform);
      - 4-40 Hz -> decimated by 2 -> 11 x 512 EEG (`eeg.npy`, float32, indexed by distinct waveform).
  * Exact-copy identity is tracked in memory per session via SHA-256 of the contiguous float64 full-trial
    array, plus global uniqueness of the scored MI-window SHA-256 across distinct waveforms.
  * Privacy: waveform digests and source subject strings are never printed or written to default outputs.
    Only numeric indices (`participant`, `waveform`, `session`, `file_run`, `idx_in_file`, `label`,
    `canonical`, `b_trial_id`) are written to `instances.npz` (and counts only to `BUILD_RECEIPT.json`).

Outputs match the `refits-copies` store contract (docs/UNIT_LAYOUT.md):
  * `instances.npz`: row-aligned `participant`, `label`, `waveform`, `session`, `file_run`,
    `idx_in_file`, `canonical`, `b_trial_id`.
  * `covs.npy`: (n_distinct, 11, 11) float64, indexed by `waveform`.
  * `eeg.npy`: (n_distinct, 11, 512) float32, indexed by `waveform`.
  * `distinct.npz`: waveform-aligned `participant`, `session`, `origin_run`, `label`, `multiplicity`
    (plus `v3_idx` when `--v3` is supplied; raw hashes omitted unless `write_private_hashes=True`).
"""

from __future__ import annotations

import collections
import hashlib
import os
import re
from pathlib import Path

import numpy as np

from .lee2019_historical import causal_bandpass, oas_cov

FS = 256
N_SAMPLES = 4352
MI_START = 9 * FS
MI_END = 13 * FS
CHANNELS = ("FC3", "FC4", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP3", "CP4")
RUN_PATTERN = re.compile(r"run-(\d+)_eeg\.mat$")


def _trial_digest(trial: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(trial, dtype=np.float64).tobytes()).hexdigest()


def _parse_active_channels(cfg) -> list[str]:
    entries = cfg[0] if getattr(cfg, "ndim", 0) >= 2 else cfg
    names: list[str] = []
    for entry in entries:
        if isinstance(entry, np.void) or getattr(getattr(entry, "dtype", None), "names", None):
            label_node, val_node = entry[0], entry[1]
        elif isinstance(entry, (list, tuple)):
            label_node, val_node = entry[0], entry[1]
        else:
            flat = np.asarray(entry, dtype=object).ravel()
            label_node, val_node = flat[0], flat[1]
        if np.asarray(val_node).sum():
            node = label_node
            while isinstance(node, np.ndarray) and node.dtype == object and node.size == 1:
                node = node.ravel()[0]
            raw_name = np.asarray(node).ravel()[0]
            names.append(str(raw_name.item() if hasattr(raw_name, "item") else raw_name))
    return names


def load_run_mat(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one HS-Stroke run MAT file; returns (EEGdata [11, 4352, n], labels [n] int in {1, 2})."""
    import scipy.io as sio

    p = Path(path)
    mat = sio.loadmat(p, verify_compressed_data_integrity=False)
    for req in ("EEGdata", "EEGdatalabel", "configuration_channel"):
        if req not in mat:
            raise ValueError(f"{p.name}: missing required MAT variable {req!r}")
    data = mat["EEGdata"]
    labels = np.asarray(mat["EEGdatalabel"]).ravel().astype(np.int64)
    if data.ndim == 2 and labels.size == 1:
        data = data[:, :, None]
    active = _parse_active_channels(mat["configuration_channel"])
    if tuple(active) != CHANNELS:
        raise ValueError(f"{p.name}: unexpected active channel list ({len(active)} channels)")
    if data.dtype != np.float64:
        raise ValueError(f"{p.name}: expected float64 EEGdata, got {data.dtype}")
    if data.shape[:2] != (len(CHANNELS), N_SAMPLES) or data.shape[2] != labels.size:
        raise ValueError(f"{p.name}: unexpected EEGdata shape {data.shape} for {labels.size} labels")
    if not set(np.unique(labels).tolist()) <= {1, 2}:
        raise ValueError(f"{p.name}: labels must lie in {{1, 2}}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{p.name}: non-finite sample in EEGdata")
    return data, labels


def trial_features(raw_volts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (11x11 OAS covariance, 11x512 float32 EEG) for one (11, 4352) float64 trial in volts."""
    uv = np.asarray(raw_volts, dtype=np.float64) * 1e6
    mi_cov_ts = causal_bandpass(uv, 8.0, 30.0, FS)[:, MI_START:MI_END]
    cov = oas_cov(mi_cov_ts.T)
    mi_eeg_ts = causal_bandpass(uv, 4.0, 40.0, FS)[:, MI_START:MI_END][:, ::2].astype(np.float32)
    return cov, mi_eeg_ts


def discover_sessions(root: str | Path) -> list[tuple[str, str]]:
    """Return sorted (sub-*, ses-*) directory pairs beneath root."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(str(base))
    pairs: list[tuple[str, str]] = []
    for subj_dir in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("sub-")):
        for ses_dir in sorted(p for p in subj_dir.iterdir() if p.is_dir() and p.name.startswith("ses-")):
            pairs.append((subj_dir.name, ses_dir.name))
    return pairs


def _run_number(path: Path) -> int:
    m = RUN_PATTERN.search(path.name)
    if not m:
        raise ValueError(f"cannot parse run number from MAT filename: {path.name}")
    return int(m.group(1))


def build_store(
    v1_root: str | Path,
    out_dir: str | Path,
    v3_root: str | Path | None = None,
    *,
    write_private_hashes: bool = False,
) -> dict:
    """Build the HS-Stroke copies store into out_dir. Returns aggregate counts/checks (no hashes or names)."""
    v1 = Path(v1_root)
    out = Path(out_dir)
    sessions = discover_sessions(v1)
    if not sessions:
        raise FileNotFoundError(f"no sub-*/ses-* folders found under {v1}")
    v3: Path | None = None
    if v3_root is not None:
        v3 = Path(v3_root)
        if v1.resolve() == v3.resolve():
            raise ValueError("--v3 must point to a distinct corrected sourcedata tree, not --data")
        if discover_sessions(v3) != sessions:
            raise RuntimeError("v1 and v3 session directory layouts do not match")

    subjects = sorted({s for s, _ in sessions})
    subj_index = {s: idx for idx, s in enumerate(subjects)}

    inst: dict[str, list] = collections.defaultdict(list)
    dist: dict[str, list] = collections.defaultdict(list)
    cov_list: list[np.ndarray] = []
    eeg_list: list[np.ndarray] = []
    scored_digests: set[str] = set()
    checks = collections.Counter()

    for ses_idx, (subj_name, ses_name) in enumerate(sessions):
        files_v1 = sorted((v1 / subj_name / ses_name / "eeg").glob("*.mat"))
        if not files_v1:
            raise FileNotFoundError(f"no MAT files in session {ses_idx + 1}/{len(sessions)}")
        v3_map: dict[str, tuple[int, int, int]] | None = None
        if v3 is not None:
            files_v3 = sorted((v3 / subj_name / ses_name / "eeg").glob("*.mat"))
            if [f.name for f in files_v1] != [f.name for f in files_v3]:
                raise RuntimeError(f"v1/v3 MAT file lists differ in session {ses_idx + 1}")
            v3_map = {}
            for fv3 in files_v3:
                x3, y3 = load_run_mat(fv3)
                run_k = _run_number(fv3)
                for i in range(x3.shape[2]):
                    dig = _trial_digest(x3[:, :, i])
                    if dig in v3_map:
                        raise RuntimeError("duplicate trial detected inside corrected v3 session")
                    v3_map[dig] = (run_k, i, int(y3[i]))

        seen_in_session: dict[str, int] = {}
        copy_probe: tuple[np.ndarray, int] | None = None
        b_offset = 0
        p_idx = subj_index[subj_name]

        for fv1 in files_v1:
            x1, y1 = load_run_mat(fv1)
            run_k = _run_number(fv1)
            n_trials = x1.shape[2]
            for i in range(n_trials):
                trial = x1[:, :, i]
                lab = int(y1[i])
                dig = _trial_digest(trial)
                if v3_map is not None:
                    if dig not in v3_map:
                        raise RuntimeError("v1 trial absent from corrected v3 session")
                    if v3_map[dig][2] != lab:
                        raise RuntimeError("label conflict between v1 trial and corrected v3 trial")
                if dig in seen_in_session:
                    w_id = seen_in_session[dig]
                    if dist["label"][w_id] != lab:
                        raise RuntimeError("label conflict among exact copies in v1 session")
                    canonical = False
                    dist["multiplicity"][w_id] += 1
                    if copy_probe is None:
                        copy_probe = (trial.copy(), w_id)
                else:
                    w_id = len(dist["label"])
                    seen_in_session[dig] = w_id
                    canonical = True
                    scored_dig = _trial_digest(trial[:, MI_START:MI_END])
                    if scored_dig in scored_digests:
                        raise ValueError("scored MI window is shared by two distinct full-trial waveforms")
                    scored_digests.add(scored_dig)
                    if v3_map is not None:
                        v3_run, v3_i, _ = v3_map[dig]
                        if v3_run != run_k:
                            raise RuntimeError("canonical first-appearance run differs from corrected v3 run")
                        dist["v3_idx"].append(v3_i)
                    dist["participant"].append(p_idx)
                    dist["session"].append(ses_idx)
                    dist["origin_run"].append(run_k)
                    dist["label"].append(lab)
                    dist["multiplicity"].append(1)
                    if write_private_hashes:
                        dist["hash"].append(dig)
                    cv, en = trial_features(trial)
                    if not (np.all(np.isfinite(cv)) and np.all(np.isfinite(en))):
                        raise FloatingPointError("non-finite HS-Stroke feature array")
                    cov_list.append(cv)
                    eeg_list.append(en)

                inst["participant"].append(p_idx)
                inst["session"].append(ses_idx)
                inst["file_run"].append(run_k)
                inst["idx_in_file"].append(i)
                inst["waveform"].append(w_id)
                inst["label"].append(lab)
                inst["canonical"].append(canonical)
                inst["b_trial_id"].append(b_offset + i)
            b_offset += n_trials

        if v3_map is not None:
            if set(seen_in_session) != set(v3_map):
                raise RuntimeError("corrected v3 session does not match distinct v1 trials")
            checks["sessions_v3_equals_distinct_v1"] += 1
        if copy_probe is not None:
            cv_c, en_c = trial_features(copy_probe[0])
            w_id = copy_probe[1]
            if not (np.array_equal(cv_c, cov_list[w_id]) and np.array_equal(en_c, eeg_list[w_id])):
                raise RuntimeError("copy trial features differ from canonical waveform features")
            checks["sessions_copy_feature_identity_checked"] += 1
        if (ses_idx + 1) % 20 == 0 or ses_idx + 1 == len(sessions):
            print(f"session {ses_idx + 1}/{len(sessions)} done", flush=True)

    covs = np.stack(cov_list).astype(np.float64, copy=False)
    eegs = np.stack(eeg_list).astype(np.float32, copy=False)
    if np.linalg.eigvalsh(covs[: min(200, covs.shape[0])]).min() <= 0:
        raise FloatingPointError("non-positive-definite covariance in HS-Stroke store")

    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "instances.npz",
        participant=np.asarray(inst["participant"], dtype=np.int64),
        session=np.asarray(inst["session"], dtype=np.int64),
        file_run=np.asarray(inst["file_run"], dtype=np.int64),
        idx_in_file=np.asarray(inst["idx_in_file"], dtype=np.int64),
        waveform=np.asarray(inst["waveform"], dtype=np.int64),
        label=np.asarray(inst["label"], dtype=np.int64),
        canonical=np.asarray(inst["canonical"], dtype=bool),
        b_trial_id=np.asarray(inst["b_trial_id"], dtype=np.int64),
    )
    dist_arrays = {
        "participant": np.asarray(dist["participant"], dtype=np.int64),
        "session": np.asarray(dist["session"], dtype=np.int64),
        "origin_run": np.asarray(dist["origin_run"], dtype=np.int64),
        "label": np.asarray(dist["label"], dtype=np.int64),
        "multiplicity": np.asarray(dist["multiplicity"], dtype=np.int64),
    }
    if v3 is not None:
        dist_arrays["v3_idx"] = np.asarray(dist["v3_idx"], dtype=np.int64)
    if write_private_hashes:
        dist_arrays["hash"] = np.asarray(dist["hash"], dtype="<U64")
    dist_path = out / "distinct.npz"
    np.savez(dist_path, **dist_arrays)
    if write_private_hashes:
        try:
            os.chmod(dist_path, 0o600)
        except OSError:
            pass
    np.save(out / "covs.npy", covs)
    np.save(out / "eeg.npy", eegs)

    return {
        "participants": len(subjects),
        "sessions": len(sessions),
        "instances": len(inst["label"]),
        "distinct_waveforms": len(dist["label"]),
        "covs_shape": list(covs.shape),
        "eeg_shape": list(eegs.shape),
        "v3_verified": v3 is not None,
        "private_hashes_written": bool(write_private_hashes),
        "checks": dict(checks),
    }
