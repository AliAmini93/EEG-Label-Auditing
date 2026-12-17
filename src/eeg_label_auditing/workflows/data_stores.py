"""Window stores from the public raw data: eligibility (Dreyer2023) and build-store (Dreyer2023, Lee2019)."""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import runtime, units
from ..data import dreyer2023, hs_stroke, lee2019, lee2019_historical, stores


def run_eligibility(a) -> int:
    res = dreyer2023.eligibility(a.data)
    units.atomic_json(a.out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "eligible"} | {"eligible_count": len(res["eligible"])}))
    return 0


def _part(args):
    cohort, data, pid, parts, recipe = args
    runtime.be_nice()
    f = Path(parts) / f"part_{pid:03d}.npz"
    if not f.exists():
        mod = dreyer2023 if cohort == "dreyer2023" else (lee2019_historical if recipe == "historical" else lee2019)
        units.atomic_savez(f, **mod.participant_part(data, pid))
    return pid


def run_build(a) -> int:
    out = Path(a.out)
    if a.cohort == "hsstroke":
        if a.recipe != "package":
            raise SystemExit("--recipe historical exists for Lee2019 only")
        clock = runtime.Clock()
        info = hs_stroke.build_store(a.data, out, v3_root=a.v3, write_private_hashes=a.write_private_hashes)
        units.atomic_json(out / "BUILD_RECEIPT.json", {"cohort": "hsstroke", **info, **clock.read()})
        print(json.dumps(info))
        return 0
    if a.v3 or a.write_private_hashes:
        raise SystemExit("--v3 and --write-private-hashes apply to --cohort hsstroke only")
    if a.recipe == "historical" and a.cohort != "lee2019":
        raise SystemExit("--recipe historical exists for Lee2019 only")
    parts = out / ("parts_historical" if a.recipe == "historical" else "parts")   # the two recipes never share parts
    parts.mkdir(parents=True, exist_ok=True)
    if a.cohort == "dreyer2023":
        if not a.eligible:
            raise SystemExit("--eligible (JSON from 'eligibility') is required for Dreyer2023")
        ids = json.loads(Path(a.eligible).read_text())["eligible"]
    else:
        ids = list(lee2019.PARTICIPANTS)
    ids = ids[:a.limit or None]
    clock = runtime.Clock()
    with Pool(min(a.workers, max(1, len(ids))), initializer=runtime.be_nice) as pool:
        for i, pid in enumerate(pool.imap_unordered(_part, [(a.cohort, a.data, p, str(parts), a.recipe) for p in ids]), 1):
            print(f"participant {i}/{len(ids)} done", flush=True)
    loaded = [units.load(parts / f"part_{p:03d}.npz") for p in ids]
    if a.recipe == "historical":
        info = lee2019_historical.assemble(loaded, out)
        units.atomic_json(out / "BUILD_RECEIPT.json", {"cohort": a.cohort, "recipe": "historical", **info, **clock.read()})
        print(json.dumps(info))
        return 0
    info = stores.assemble(loaded, out)
    for kind in ("covs",):
        x = np.load(out / stores.COVS, mmap_mode="r")
        if np.linalg.eigvalsh(np.asarray(x[: min(200, x.shape[0])]).reshape(-1, x.shape[-1], x.shape[-1])).min() <= 0:
            raise FloatingPointError("non-positive-definite covariance")
    units.atomic_json(out / "BUILD_RECEIPT.json", {"cohort": a.cohort, **info, **clock.read()})
    print(json.dumps(info))
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("eligibility", help="Dreyer2023 eligibility from the raw GDF files", description=dreyer2023.__doc__, formatter_class=fmt)
    p.add_argument("--data", required=True, help="Dreyer2023 'BCI Database/Signals' folder")
    p.add_argument("--out", required=True, help="output JSON (eligible participant numbers and exclusion counts)")
    p.set_defaults(func=run_eligibility)
    p = sub.add_parser("build-store", help="window store (covariances and EEG) from the raw data", description=stores.__doc__, formatter_class=fmt)
    p.add_argument("--cohort", choices=("dreyer2023", "lee2019", "hsstroke"), required=True)
    p.add_argument("--data", required=True, help="Dreyer2023 Signals folder, Lee2019 MAT folder, or HS-Stroke v1 sourcedata folder")
    p.add_argument("--eligible", default=None, help="Dreyer2023: JSON written by 'eligibility'")
    p.add_argument("--v3", default=None, help="HS-Stroke: optional corrected v3 sourcedata folder for cross-release verification")
    p.add_argument("--write-private-hashes", action="store_true",
                   help="HS-Stroke: store per-waveform SHA-256 hashes inside distinct.npz (mode 0600, keep strictly private)")
    p.add_argument("--recipe", choices=("package", "historical"), default="package",
                   help="Lee2019 only. historical: the stores of the earlier analyses, c3/ (whole-trial 4-s, for label-free) "
                        "and c4/ (six 2-s windows incl. pre-cue, session in meta); see data/lee2019_historical.py")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run_build)
