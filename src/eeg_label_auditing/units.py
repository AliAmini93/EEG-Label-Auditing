"""Unit files: one compressed .npz per participant (layout in docs/UNIT_LAYOUT.md), written atomically."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def unit_path(out_dir: str | Path, participant: int) -> Path:
    return Path(out_dir) / f"unit_{int(participant):03d}.npz"


def atomic_savez(path: str | Path, **arrays) -> Path:
    """Write <path> via a temporary file in the same directory, then rename (a crash never leaves a partial unit)."""
    path = Path(path)
    tmp = path.with_name("." + path.name[:-4] + ".partial.npz")     # hidden name: never matches unit_*.npz
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def meta(unit: dict) -> dict:
    return json.loads(str(unit["__meta__"])) if "__meta__" in unit else {}


def complete(path: str | Path, required: tuple[str, ...], params: dict | None = None) -> bool:
    """True if the unit exists, holds every required key and (if given) was written with the same parameters."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if not all(k in z.files for k in required):
                return False
            if params is not None:
                return "__meta__" in z.files and json.loads(str(z["__meta__"])).get("params") == params
    except (OSError, ValueError):
        return False
    return True


def atomic_json(path: str | Path, obj) -> Path:
    """Write JSON atomically, creating the parent folder. Undefined statistics are written as NaN (Python json)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_jsonable) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def unit_files(dirs, what: str = "unit") -> list[Path]:
    """unit_NNN.npz files of one or more directories; FileNotFoundError if a directory is absent or holds none."""
    out = []
    for d in ([dirs] if isinstance(dirs, (str, Path)) else list(dirs or [])):
        d = Path(d)
        if not d.is_dir():
            raise FileNotFoundError(f"{what} directory not found: {d.name}")
        fs = sorted(f for f in d.glob("unit_*.npz") if f.stem[5:].isdigit())
        if not fs:
            raise FileNotFoundError(f"no unit files (unit_NNN.npz) in {what} directory {d.name}")
        out.extend(fs)
    if not out:
        raise FileNotFoundError(f"no {what} directory given")
    return out


def participant_of(path: str | Path) -> int:
    return int(Path(path).stem.split("_")[1])


def _with_profile(old: dict, params: dict) -> dict:
    """A record written before numerical profiles existed has no "numerics" key; those runs used the library defaults,
    which are the "historical" profile."""
    if isinstance(old, dict) and "numerics" in params and "numerics" not in old:
        return {**old, "numerics": "historical"}
    return old


def unit_params(path: str | Path) -> dict | None:
    """The parameter record stored in a unit file (None if the unit has none)."""
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["__meta__"])).get("params") if "__meta__" in z.files else None


def params_diff(stored: dict | None, params: dict, ignore: tuple = ()) -> list[str]:
    """Keys whose values differ between a stored record and the requested parameters (["<no record>"] if none)."""
    if stored is None:
        return ["<no parameter record>"]
    params = json.loads(json.dumps(params, default=_jsonable))
    old = _with_profile(stored, params)
    return sorted(k for k in set(old) | set(params) if k not in ignore and old.get(k) != params.get(k))


def lock_params(out_dir: str | Path, params: dict) -> None:
    """Record the parameters of the units in out_dir (RUN_PARAMS.json); refuse to add units built with other
    parameters, or to units of unknown parameters, so that a resumed run never mixes settings."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "RUN_PARAMS.json"
    params = json.loads(json.dumps(params, default=_jsonable))
    if f.exists():
        old = _with_profile(json.loads(f.read_text(encoding="utf-8")), params)
        if old != params:
            diff = ", ".join(sorted(k for k in set(old) | set(params) if old.get(k) != params.get(k)))
            raise SystemExit(f"error: the output folder holds units written with other parameters ({diff}); use a new --out")
        return
    if any(f.stem[5:].isdigit() for f in out.glob("unit_*.npz")):
        raise SystemExit("error: the output folder holds units without a parameter record (RUN_PARAMS.json); use a new --out")
    atomic_json(f, params)


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def fmt_cell(v) -> str:
    """TSV cell: floats with repr precision (unrounded), booleans as True/False, None as empty."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, default=_jsonable)
    return str(v)


def atomic_tsv(path: str | Path, rows: list[dict], header_lines: tuple = ()) -> Path:
    """Write rows as a tab-separated table atomically (columns from the first row, in order; '#' lines first)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0]) if rows else []
    for r in rows:
        cols += [k for k in r if k not in cols]
    lines = [f"# {h}" for h in header_lines] + ["\t".join(cols)]
    lines += ["\t".join(fmt_cell(r.get(c)) for c in cols) for r in rows]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_tsv(path: str | Path) -> list[dict]:
    """Rows of a tab-separated table as strings ('#' lines skipped)."""
    import csv

    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"))
