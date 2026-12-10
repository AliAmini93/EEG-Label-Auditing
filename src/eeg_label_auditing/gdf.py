"""Minimal GDF 1.x header and event-table parser, written from the GDF 1.x layout (Schloegl 2006).

Reads only bytes: fixed header (256 bytes), variable header (256 bytes per signal), and the event table placed after
the data records. No sample is decoded. Positions are returned exactly as stored (GDF stores 1-based positions; the
1-based convention is checked against MNE by the caller, not assumed here).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

GDF_TYPE_BYTES = {0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 6: 4, 7: 8, 8: 8, 16: 4, 17: 8, 18: 16,
                  255 + 24: 3, 511 + 24: 3}


def parse(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        fixed = fh.read(256)
        version = fixed[:8].decode("ascii", "replace")
        if not version.startswith("GDF 1."):
            raise ValueError(f"unsupported GDF version {version!r}")
        header_bytes = struct.unpack("<q", fixed[184:192])[0]
        n_records = struct.unpack("<q", fixed[236:244])[0]
        dur_num, dur_den = struct.unpack("<II", fixed[244:252])
        ns = struct.unpack("<I", fixed[252:256])[0]
        var = fh.read(256 * ns)
        if header_bytes != 256 * (ns + 1):
            raise ValueError("header length does not match the number of signals")

        def field(offset: int, width: int) -> list[bytes]:
            return [var[offset + i * width: offset + (i + 1) * width] for i in range(ns)]

        o = 0
        labels = [b.decode("latin-1").strip("\x00 ").strip() for b in field(o, 16)]
        o += 16 * ns
        o += 80 * ns                                    # transducer
        phys_dim = [b.decode("latin-1").strip("\x00 ").strip() for b in field(o, 8)]
        o += 8 * ns
        phys_min = np.frombuffer(var[o:o + 8 * ns], dtype="<f8")
        o += 8 * ns
        phys_max = np.frombuffer(var[o:o + 8 * ns], dtype="<f8")
        o += 8 * ns
        dig_min = np.frombuffer(var[o:o + 8 * ns], dtype="<i8")
        o += 8 * ns
        dig_max = np.frombuffer(var[o:o + 8 * ns], dtype="<i8")
        o += 8 * ns
        o += 80 * ns                                    # prefiltering
        spr = np.frombuffer(var[o:o + 4 * ns], dtype="<u4").astype(np.int64)
        o += 4 * ns
        dtype = np.frombuffer(var[o:o + 4 * ns], dtype="<u4").astype(np.int64)
        record_bytes = int(sum(int(s) * GDF_TYPE_BYTES[int(t)] for s, t in zip(spr, dtype)))
        fh.seek(header_bytes + n_records * record_bytes)
        et = fh.read(8)
        if len(et) < 8:
            raise ValueError("no event table")
        mode = et[0]
        ev_rate = et[1] + 256 * (et[2] + 256 * et[3])
        n_ev = struct.unpack("<I", et[4:8])[0]
        pos = np.frombuffer(fh.read(4 * n_ev), dtype="<u4").astype(np.int64)
        typ = np.frombuffer(fh.read(2 * n_ev), dtype="<u2").astype(np.int64)
        extra = fh.read()
    fs = spr / (dur_num / dur_den) if dur_num else spr.astype(float)
    expected_extra = 6 * n_ev if mode == 3 else 0
    return {"version": version, "n_signals": int(ns), "labels": labels, "physical_dimension": phys_dim,
            "physical_min": phys_min, "physical_max": phys_max, "digital_min": dig_min, "digital_max": dig_max,
            "samples_per_record": spr, "data_type": dtype, "n_records": int(n_records), "record_seconds": dur_num / dur_den if dur_den else float("nan"),
            "fs": fs, "event_mode": int(mode), "event_rate": int(ev_rate), "event_pos_stored": pos, "event_type": typ,
            "trailing_bytes_ok": len(extra) == expected_extra, "n_samples": int(n_records * spr.max())}
