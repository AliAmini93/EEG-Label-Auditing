"""compare-stores: integrity comparison of two window stores of the same cohort (for example a rebuild against an
earlier build), by tolerance tier, with counts only (no identifiers, no digests, no paths in the output).

Per window: EEG T0 bitwise equal; T1 largest |difference| <= 1e-4 (store units) and, per channel, largest |difference| /
largest |earlier value| <= 1e-5; T2 otherwise. Covariance T0 bitwise equal; T1 relative Frobenius difference <= 1e-6;
T2 otherwise. Both stores must hold the same meta fields, and every meta array must be equal. Pass: >= 99.9 % of windows
T0 or T1 in each store, and equal meta. The tiers and the pass rule are those of the earlier Dreyer2023 integrity
rebuild. That rebuild also compared raw-file digests and duplicate-window digests; those identifying stages are not
part of this package.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import units
from ..data import stores

PASS_SHARE = 0.999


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


def run(a) -> int:
    res = compare(a.new, a.old)
    units.atomic_json(a.out, res)
    s = "; ".join(f"{k}: T0 {v['T0']}, T1 {v['T1']}, T2 {v['T2']}" for k, v in res["stores"].items() if isinstance(v, dict) and "T0" in v)
    print(f"meta equal: {res['meta_pass']}; {s}; pass: {res['pass']}")
    return 0 if res["pass"] else 5


def add_parser(sub) -> None:
    p = sub.add_parser("compare-stores", help="integrity: compare two window stores by tolerance tier (counts only)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", required=True, help="rebuilt store")
    p.add_argument("--old", required=True, help="earlier store")
    p.add_argument("--out", required=True, help="output JSON (counts, tiers, booleans)")
    p.set_defaults(func=run)
