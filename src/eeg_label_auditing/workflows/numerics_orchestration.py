"""Numerical-repeatability campaign orchestration: job matrix, gates, targeted reruns, and D1 analysis.

Commands:
  numerics-rerun    generate the planned job matrix (555 rows, matching the v2 Option D+ protocol) and, only
                    when `--execute` is explicitly supplied with targeted filters, run selected synthetic
                    probe or 31-run network jobs. Defaults to dry-run; never launches a full GPU campaign.
  numerics-gates    evaluate the v2 gate decision rules (deterministic gate D and historical gate H, plus
                    real-data job eligibility) from a D0 summary JSON and synthetic-cohort noise-share table
                    (or rehearsal unit folder), writing `GATES.json`.
  numerics-analyse  compare a baseline (R0) and one or more completed 31-run rerun realizations (detections,
                    guards, pairwise prediction agreement, decision agreement, and execution-noise share rho).
                    Reads participant-level units; writes cohort-level TSV/JSON aggregates only. No rerun
                    replaces R0.

Notes:
  * In the archived campaign, `GPU-DET-FP32` bit-identity held across the 30-model and 55-model layouts
    (layout identity, not an identical deterministic repeat on real data). `GPU-DET-TF32` is a diagnostic-only
    regime that departed from both other modes.
  * `numerics-rerun --execute` maps `GPU-DEF` -> `historical` and `GPU-DET-FP32` -> `deterministic_fp32` via
    `numerics.setup` (no silent profile or device fallback).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import matched as e1
from .. import numerics, recovery as es, runtime, scoring, units
from . import matched_analyse as ma
from . import numerics_probe as npb

NETS = ("Shallow", "EEGNet")
GPU_REGIMES = ("GPU-DET-FP32", "GPU-DET-TF32", "GPU-DEF")
DET_REGIMES = ("GPU-DET-FP32", "GPU-DET-TF32")
GROUPS = {"R480": ("N2000", "G2000"), "R1200": ("G500", "W500")}
ROWS = {"R480": 480, "R1200": 1200}
RUNS31 = ["run0"] + [f"LD{i}" for i in range(1, 11)] + [f"IRL{i}" for i in range(1, 11)] + [f"PERMF{i}" for i in range(1, 11)]
DUPLICATES = ("LD1", "LD2", "IRL1", "IRL2")
CORE_M = (7, 55, 65)
LAYOUT_M = {"Shallow": (30, 110), "EEGNet": ()}
STEP_M = {"Shallow": (55, 110), "EEGNet": (55, 65)}
LAMS = (1e-5, 1e-2)
NEEDS_M = {"DEF30": 30, "DET30": 30, "DEFHIST": 110}
ROW_SLICES = {"LD": slice(1, 11), "IRL": slice(11, 21), "PERMF": slice(21, 31)}
ARMS = ("LD", "IRL", "PERMF")
ALL_ARMS = ARMS + ("LD_HTc", "IRL_HTc")
REFERENCE = {"N2000": "G2000", "W500": "G500", "S": "S0"}
DEFAULT_NOISE_LIMIT = 0.10
KS = (2, 4, 10)

REALIZATIONS = {
    "DEF55A": {"regime": "GPU-DEF", "layout": "M55", "nets": ("Shallow", "EEGNet"), "gate": "H", "purpose": "historical GPU mode, uniform groups"},
    "DEF55B": {"regime": "GPU-DEF", "layout": "M55", "nets": ("Shallow", "EEGNet"), "gate": "H", "purpose": "identical repeat of DEF55A"},
    "DEFHIST": {"regime": "GPU-DEF", "layout": "HIST", "nets": ("Shallow", "EEGNet"), "gate": "H", "purpose": "historical GPU mode and historical groups"},
    "DEF30": {"regime": "GPU-DEF", "layout": "MIX30", "nets": ("Shallow",), "gate": "H", "purpose": "other group size, historical GPU mode"},
    "DET55": {"regime": "GPU-DET-FP32", "layout": "M55", "nets": ("Shallow", "EEGNet"), "gate": "D", "purpose": "deterministic configuration"},
    "DET30": {"regime": "GPU-DET-FP32", "layout": "MIX30", "nets": ("Shallow",), "gate": "D", "purpose": "other group size, siblings and slots, deterministic"},
    "DTF55": {"regime": "GPU-DET-TF32", "layout": "M55", "nets": ("Shallow",), "gate": "D", "purpose": "deterministic with TF32: separates arithmetic from kernel choice"},
    "DET55R": {"regime": "GPU-DET-FP32", "layout": "M55", "nets": ("Shallow", "EEGNet"), "gate": "D", "purpose": "conditional repeat of DET55"},
}

D1_REQUIRED = (
    ("DEF55A", "Shallow"), ("DET55", "Shallow"), ("DEF55B", "Shallow"), ("DEFHIST", "Shallow"),
    ("DEF55A", "EEGNet"), ("DET55", "EEGNet"), ("DEF30", "Shallow"), ("DET30", "Shallow"),
    ("DEFHIST", "EEGNet"), ("DTF55", "Shallow"),
)
D1_CONDITIONAL = (("DET55R", "Shallow"), ("DEF55B", "EEGNet"), ("DET55R", "EEGNet"))
REHEARSAL = (
    ("DEF55A", "Shallow", 24), ("DEF55B", "Shallow", 24), ("DET55", "Shallow", 24), ("DEFHIST", "Shallow", 4),
    ("DEF30", "Shallow", 4), ("DET30", "Shallow", 4), ("DTF55", "Shallow", 4),
    ("DEF55A", "EEGNet", 12), ("DEF55B", "EEGNet", 12), ("DET55", "EEGNet", 4), ("DEFHIST", "EEGNet", 4),
)

_r = lambda a, i, j: [f"{a}{x}" for x in range(i, j + 1)]  # noqa: E731


def _chunk(runs: list[str], M: int) -> list[tuple]:
    act = [(k, r) for k in range(5) for r in runs]
    if len(act) > M:
        raise ValueError("too many models for chunk size")
    return act + [(i % 5, None) for i in range(M - len(act))]


def _m55() -> list[list[tuple]]:
    return [_chunk(["run0"] + _r("LD", 1, 10), 55), _chunk(_r("IRL", 1, 10), 55), _chunk(_r("PERMF", 1, 10), 55)]


@functools.lru_cache(maxsize=1)
def _mix30() -> list[list[tuple]]:
    m55 = _m55()
    slot = {x: s for c in m55 for s, x in enumerate(c) if x[1]}
    near = {frozenset(q) for c in m55 for q in zip(c, c[1:]) if q[0][1] and q[1][1]}
    jobs = [(k, r) for k in range(5) for r in RUNS31]
    for seed in range(10_000):
        o = [jobs[i] for i in np.random.default_rng([30, seed]).permutation(155)]
        cut = [o[i:i + 30] for i in range(0, 155, 30)]
        if all(slot[x] != s for c in cut for s, x in enumerate(c)) and not any(frozenset(q) in near for c in cut for q in zip(c, c[1:])):
            cut[-1] = cut[-1] + [(i % 5, None) for i in range(30 - len(cut[-1]))]
            return cut
    raise RuntimeError("no valid MIX30 layout found")


def layout(name: str) -> list[list[tuple]]:
    """Return group-chunk slot layout (M55, MIX30, HIST110, or HIST55)."""
    if name == "M55":
        return _m55()
    if name == "MIX30":
        return _mix30()
    if name in ("HIST110", "HIST55"):
        new = [(k, x) for k in range(5) for x in _r("LD", 1, 2) + _r("IRL", 1, 10) + _r("PERMF", 1, 10)]
        return [_chunk(["run0"] + _r("LD", 1, 10) + _r("IRL", 1, 2), 65)] + ([new] if name == "HIST110" else [new[:55], new[55:]])
    raise ValueError(f"unknown layout {name!r}")


def layout_for(realization: str, net: str, hist_cap: int) -> str:
    lay = REALIZATIONS[realization]["layout"]
    if lay != "HIST":
        return lay
    if hist_cap not in (110, 55):
        raise ValueError("unknown historical group size (expected 55 or 110)")
    return "HIST110" if hist_cap == 110 and net == "Shallow" else "HIST55"


def scored_slots(name: str) -> tuple[list[tuple], list[tuple]]:
    """Return (primary scored slots, duplicate fit slots) as (chunk, slot, fold, run) tuples."""
    keep, dup = [], []
    for c, slots in enumerate(layout(name)):
        for s, (k, r) in enumerate(slots):
            if r is None:
                continue
            second = name.startswith("HIST") and ((c == 0 and r.startswith("IRL")) or (c > 0 and r.startswith("LD")))
            (dup if second else keep).append((c, s, k, r))
    if len({(k, r) for _, _, k, r in keep}) != 155 or len(keep) != 155:
        raise ValueError("incomplete layout")
    return keep, dup


def layout_hash(name: str) -> str:
    return hashlib.sha256(json.dumps([layout(name), scored_slots(name)]).encode()).hexdigest()


def cpu_jobs() -> list[dict]:
    out = []
    for net in NETS:
        for rows in (480, 1200):
            for M, arms in ((1, "A"), (3, "ACDN"), (7, "ACDN")):
                for arm in arms:
                    out.append({"plan": "d0-cpu", "stage": "F64", "regime": "CPU-F64-1T", "net": net, "rows": rows,
                                "M": M, "rep": 0, "arms": f"{arm}:20", "data": "W", "lam": 0.0, "states": False})
    return sorted(out, key=lambda j: -(j["M"] * j["rows"] * (4 if j["net"] == "EEGNet" else 1)))


def d0_jobs() -> list[dict]:
    out = []

    def add(kind, regime, net, rows, M, rep, arms="", data="W", lam=0.0, states=False):
        out.append({"plan": "d0", "stage": kind, "regime": regime, "net": net, "rows": rows,
                    "M": M, "rep": rep, "arms": arms, "data": data, "lam": lam, "states": states})

    for reg in GPU_REGIMES:
        for net in NETS:
            for rows in (480, 1200):
                for M in CORE_M:
                    for rep in range(3):
                        st = reg == "GPU-DET-FP32" and rep == 0 and M in STEP_M[net]
                        add("MAIN", reg, net, rows, M, rep, "A:100,B:100,C:100,D:100" + (",N:20,A2:20" if rep == 0 else ""), states=st)
                for M in LAYOUT_M[net]:
                    for rep in range(3):
                        add("LAYOUT", reg, net, rows, M, rep, "A:100,C:100,D:100",
                            states=reg == "GPU-DET-FP32" and rep == 0 and M in STEP_M[net])
                for M in (1,) + ((30,) if net == "EEGNet" else ()):
                    add("CROSS", reg, net, rows, M, 0, "A:100")
                for data in ("S", "N"):
                    for rep in range(3):
                        add("DATA", reg, net, rows, 55, rep, "A:100,C:100,D:100", data)
                for lam in LAMS:
                    for M in (7, 55):
                        for rep in range(3):
                            add("POSCTRL", reg, net, rows, M, rep, "A:20,C:20,D:20", lam=lam)
                for M in STEP_M[net]:
                    for rep in range(3):
                        add("STEP", reg, net, rows, M, rep)
    return out


def train_jobs(plan: str) -> list[dict]:
    if plan == "rehearsal":
        return [{"plan": "rehearsal", "mode": "rehearsal", "realization": r, "net": n, "group": g, "cohort_n": c}
                for r, n, c in REHEARSAL for g in GROUPS]
    if plan not in ("bgate", "d1", "d1-cond"):
        raise ValueError(f"unknown train plan {plan!r}")
    order = D1_CONDITIONAL if plan == "d1-cond" else D1_REQUIRED
    mode = "bench" if plan == "bgate" else "d1"
    return [{"plan": plan, "mode": mode, "realization": r, "net": n, "group": g}
            for r, n in order for g in ("R1200", "R480")]


def planned_matrix() -> list[dict]:
    """Return the exact 555-row planned job matrix matching v2_plan.py."""
    out: list[dict] = []

    def add(**k):
        out.append({"row": len(out) + 1, **k})

    for j in cpu_jobs() + d0_jobs():
        add(stage="D0-v2 " + j["stage"], mode=j["regime"], net=j["net"], rows=str(j["rows"]), group_sizes=str(j["M"]),
            data=f"synthetic {j['data']}", repeat=str(j["rep"]),
            arms_epochs=j["arms"] or "A,C,D: one step at epochs 20 and 100",
            planted_path="0, 1e-05, 0.01" if j["stage"] == "STEP" else f"{j['lam']:g}",
            participants="0", condition="always")
    add(stage="D0-v2 CONFIRM", mode="GPU-DEF", net="as listed", rows="as listed", group_sizes="as listed",
        data="as listed", repeat="3-5", arms_epochs="A and the arm in question", planted_path="0",
        participants="0", condition="only for a reproducible default-mode exceedance listed in D0_SUMMARY.json")
    for plan, stage, cond in (
        ("rehearsal", "synthetic cohort", "after the D0-v2 grid"),
        ("bgate", "benchmark", "gates passed for this job"),
        ("d1", "real data", "gates and benchmark passed for this job"),
        ("d1-cond", "real data, conditional", "as above, and the two reference runs differ or cannot be compared"),
    ):
        for j in train_jobs(plan):
            rz = REALIZATIONS[j["realization"]]
            lays = sorted({layout_for(j["realization"], j["net"], c) for c in (55, 110)})
            add(stage=f"{stage} {j['realization']}", mode=rz["regime"], net=j["net"], rows=j["group"][1:],
                group_sizes=" or ".join("+".join(str(len(c)) for c in layout(x)) for x in lays),
                data="synthetic" if plan == "rehearsal" else "Dreyer2023 " + " ".join(GROUPS[j["group"]]),
                repeat="0", arms_epochs="run0, LD 1-10, IRL 1-10, PERM-F 1-10; 100 epochs",
                planted_path="0", participants=str(j.get("cohort_n", 2 if plan == "bgate" else 83)),
                condition=cond)
    return out


def jobs_for_plan(plan: str) -> list[dict]:
    if plan == "d0-cpu":
        return cpu_jobs()
    if plan == "d0":
        return d0_jobs()
    if plan in ("rehearsal", "bgate", "d1", "d1-cond"):
        return train_jobs(plan)
    if plan == "all":
        return cpu_jobs() + d0_jobs() + train_jobs("rehearsal") + train_jobs("bgate") + train_jobs("d1") + train_jobs("d1-cond")
    raise ValueError(f"unknown plan {plan!r}")


def decide_gates(d0_summary: dict, cohort_info: dict[tuple[str, str], dict]) -> dict:
    """Evaluate deterministic gates D, historical gate H, and per-job eligibility (v2 acceptance criteria)."""
    F = {(f["criterion"], f["net"], f["rows"], f["regime"], f.get("only_for_group_size", 0)): f
         for f in d0_summary.get("failures", [])}

    def has(crits, net, n, reg, M=0):
        return [f"{c} ({reg}): {F[c, net, n, reg, M]['n']} finding(s), first: {F[c, net, n, reg, M]['first'][0]}"
                for c in crits if (c, net, n, reg, M) in F]

    gates, jobs = {}, {}
    for net in NETS:
        for g, n in ROWS.items():
            f64 = has(("complete", "state", "float64"), net, n, "CPU-F64-1T")
            crit = ("complete", "state", "repeat", "sibling", "negative_control", "positive_control")
            e = {"D_" + reg: f64 + has(crit, net, n, reg) for reg in DET_REGIMES}
            c = cohort_info.get((net, g), {"complete": {}, "evaluated": False, "max_rho": None, "max_rho_boot_hi": None, "cells_above_limit": []})
            h = has(("complete", "state", "sibling", "positive_control", "prediction_agreement"), net, n, "GPU-DEF")
            old = has(("logit_limit",), net, n, "GPU-DEF")
            if n == 480:
                h += old
            h += ["noise share not evaluated"] if not c["evaluated"] else [f"noise share above the limit: {x}" for x in c["cells_above_limit"]]
            e["H"] = h
            gates[f"{net}|{g}"] = {
                "rows": n,
                **{k: {"passed": not v, "reasons": v} for k, v in e.items()},
                "max_rho": c["max_rho"],
                "max_rho_boot_hi": c["max_rho_boot_hi"],
                "version1_logit_limit_met": not old,
                "version1_logit_limit_findings": old,
            }
            for rz, d in REALIZATIONS.items():
                if net not in d["nets"]:
                    continue
                reg = d["regime"]
                why = list(e["D_GPU-DET-FP32" if reg == "GPU-DEF" else "D_" + reg]) + (h if reg == "GPU-DEF" else [])
                M = NEEDS_M.get(rz, 0)
                if M in LAYOUT_M[net]:
                    why += has(crit + ("prediction_agreement",) + (("logit_limit",) if n == 480 else ()), net, n, reg, M)
                base = {"DET55R": "DET55"}.get(rz, rz)
                if not c["complete"].get(base, False):
                    why.append(f"the synthetic rehearsal of {base} is not complete")
                jobs[f"{rz}|{net}|{g}"] = {"eligible": not why, "reasons": why}
    return {"gates": gates, "jobs": jobs}


def _assigned31(d: dict) -> np.ndarray:
    f = lambda b: np.where(b, 1 - d["y"][None, :], d["y"][None, :])  # noqa: E731
    return np.concatenate([d["y"][None, :], f(d["ld"]), f(d["irl"]), d["z"]]).astype(np.int64)


def unit_stats_31(u: dict, d: dict, tags: tuple[str, ...]) -> dict:
    """Compute per-refit matched-audit arm statistics for a 31-run unit (run0, LD1-10, IRL1-10, PERMF1-10)."""
    out = {}
    for t in tags:
        trial, fold = d[f"{t}__trial"], d[f"{t}__fold"]
        S = scoring.unit_scores(u[f"{t}__pred"], d["y"], trial)
        out[t] = ma.ld_ir_pm(S[ROW_SLICES["LD"]], d["ld"], S[ROW_SLICES["IRL"]], d["irl"],
                             S[ROW_SLICES["PERMF"]], d["z"] != d["y"][None, :], None, None, S[0])
        if t == "G500" and u.get("G500__predep") is not None:
            P = np.unpackbits(u["G500__predep"], axis=-1, count=trial.size).astype(bool)
            s_pred, s0_pred = es.select_epochs(P, _assigned31(d)[:, trial], fold, trial)
            for nm, pp in (("S", s_pred), ("S0", s0_pred)):
                Ss = scoring.unit_scores(pp, d["y"], trial)
                out[nm] = ma.ld_ir_pm(Ss[ROW_SLICES["LD"]], d["ld"], Ss[ROW_SLICES["IRL"]], d["irl"],
                                      Ss[ROW_SLICES["PERMF"]], d["z"] != d["y"][None, :], None, None, Ss[0])
    return out


def design_of_unit(z: dict, tags: tuple[str, ...]) -> dict:
    d = {"y": z["y"].astype(np.int64), "ld": z["ld_flip"].astype(bool)[:10],
         "irl": z["irl_flip"].astype(bool)[:10], "z": z["perm_z"].astype(np.int64)[:10]}
    for t in tags:
        d[f"{t}__trial"] = z[f"{t}__trial"].astype(np.int64)
        d[f"{t}__fold"] = z[f"{t}__fold"].astype(np.int64)
    return d


def analyse_d1(realizations: dict[str, str | Path], net: str, group: str, *, n_boot: int = 10_000,
               noise_limit: float = DEFAULT_NOISE_LIMIT) -> dict:
    """Compare one or more 31-run realization folders for one (net, group) without modifying R0."""
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; choose from {', '.join(GROUPS)}")
    tags = GROUPS[group]
    loaded: dict[str, dict[int, dict]] = {}
    for label, folder in realizations.items():
        loaded[label] = {units.participant_of(f): units.load(f) for f in units.unit_files([str(folder)])}
    ids = sorted(set.intersection(*(set(v) for v in loaded.values()))) if loaded else []
    if len(ids) < 2:
        raise ValueError("need at least two common participants across realizations")
    first = next(iter(loaded))
    designs = {p: design_of_unit(loaded[first][p], tags) for p in ids}
    stats_map: dict[tuple[str, str], dict[int, dict]] = {}
    for label, umap in loaded.items():
        for p in ids:
            dp = design_of_unit(umap[p], tags)
            if not all(np.array_equal(dp[k], designs[p][k]) for k in designs[p]):
                raise ValueError(f"design mismatch in realization {label} for participant index {p}")
            st = unit_stats_31(umap[p], designs[p], tags)
            for route, vals in st.items():
                stats_map.setdefault((label, route), {})[p] = vals

    routes = sorted({r for _, r in stats_map})
    det_rows = []
    decs = {}
    for (label, route), pmap in sorted(stats_map.items()):
        for arm in ALL_ARMS:
            for k in KS:
                ds_list = [e1.decide(pmap[p][arm], k) for p in ids]
                decs[(label, route, arm, k)] = ds_list
                cd, gd = e1.cohort_detection(ds_list), e1.guard(ds_list)
                nul, is_ref = gd["null_mean"], route in REFERENCE.values()
                det_rows.append({
                    "realization": label, "net": net, "route": route, "arm": arm, "k": k,
                    "role": "reference" if is_ref else "leaky route", "n": cd["n"], "detected": cd["detected"],
                    "rate": cd["rate"], "cp_lo": cd["cp95"][0], "cp_hi": cd["cp95"][1], "undefined": cd["undefined"],
                    "mean_stat": nul["mean"], "mean_lo": nul["lo"], "mean_hi": nul["hi"],
                    "guard_failed": gd["failed"] if is_ref else None,
                })

    pred_rows, noise_rows = [], []
    labels = list(realizations)
    for la, lb in combinations(labels, 2):
        for t in tags:
            same = tot = 0
            for p in ids:
                pa, pb = loaded[la][p][f"{t}__pred"], loaded[lb][p][f"{t}__pred"]
                if pa.shape != pb.shape:
                    raise ValueError(f"prediction shape mismatch on {t}: {pa.shape} vs {pb.shape}")
                same += int((pa == pb).sum())
                tot += int(pa.size)
            pred_rows.append({
                "net": net, "route": t, "pair": f"{la}-{lb}", "a": la, "b": lb, "participants": len(ids),
                "predictions_identical": same, "predictions_total": tot,
                "agreement": same / max(tot, 1), "disagreement_pct": 100.0 * (1.0 - same / max(tot, 1)),
                "bit_identical": same == tot,
            })
        for route in routes:
            for arm in ALL_ARMS:
                A = np.stack([stats_map[(la, route)][p][arm][:10] for p in ids])
                B = np.stack([stats_map[(lb, route)][p][arm][:10] for p in ids])
                ns = npb.noise_share(A, B, n_boot=n_boot)
                noise_rows.append({
                    "net": net, "route": route, "arm": arm, "pair": f"{la}-{lb}", "a": la, "b": lb,
                    "limit": noise_limit, "exceeds_limit": bool(ns["rho_gate"] > noise_limit), **ns,
                })
    summary = {
        "workflow": "numerics-analyse", "net": net, "group": group, "realizations": labels,
        "participants": len(ids), "routes": routes, "noise_limit": noise_limit,
        "detection_rows": len(det_rows), "prediction_pairs": len(pred_rows),
        "noise_rows_above_limit": sum(r["exceeds_limit"] for r in noise_rows),
        "note": "CONDITIONAL_SUBSET_SENSITIVITY; no rerun replaces R0.",
    }
    return {"detections": det_rows, "prediction_agreement": pred_rows, "noise_share": noise_rows, "summary": summary}


def run_rerun(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.plan == "matrix":
        if a.execute:
            raise SystemExit("plan 'matrix' is dry-run only; choose a specific plan with --job-index, --realization, or --stage")
        rows = planned_matrix()
        units.atomic_tsv(out / "PLANNED_JOB_MATRIX.tsv", rows,
                         ("planned numerical-repeatability job matrix (v2 Option D+); dry-run only",))
        print(f"wrote {len(rows)} rows to PLANNED_JOB_MATRIX.tsv")
        return 0
    jobs = jobs_for_plan(a.plan)
    indexed = [{"job_index": i, **j} for i, j in enumerate(jobs)]
    if a.job_index:
        want = set(a.job_index)
        indexed = [j for j in indexed if j["job_index"] in want]
    if a.realization:
        want_r = set(a.realization)
        indexed = [j for j in indexed if j.get("realization") in want_r]
    if a.net:
        want_n = set(a.net)
        indexed = [j for j in indexed if j.get("net") in want_n]
    if a.group:
        want_g = set(a.group)
        indexed = [j for j in indexed if j.get("group") in want_g]
    if a.stage:
        want_s = set(a.stage)
        indexed = [j for j in indexed if j.get("stage") in want_s]

    if not indexed:
        raise SystemExit("no jobs matched the requested plan and filters")

    if not a.execute:
        units.atomic_tsv(out / "SELECTED_JOBS.tsv", indexed, (f"dry-run job selection for plan={a.plan}",))
        print(f"dry-run: {len(indexed)} job(s) selected for plan {a.plan} (pass --execute to run targeted jobs)")
        return 0

    if not (a.job_index or a.realization or a.stage):
        raise SystemExit("refusing blanket execution without --job-index, --realization, or --stage filter")

    gates = None
    if a.plan in ("d1", "d1-cond") and not a.allow_ungated:
        if not a.gates:
            raise SystemExit(f"--gates GATES.json is required to execute plan {a.plan} (or pass --allow-ungated)")
        gates = json.loads(Path(a.gates).read_text(encoding="utf-8"))

    executed = []
    for j in indexed:
        if "arms" in j:
            # Execute targeted synthetic probe job
            regime = j["regime"]
            if regime == "GPU-DEF":
                prof, dev = "historical", "cuda"
            elif regime == "GPU-DET-FP32":
                prof, dev = "deterministic_fp32", "cuda"
            elif regime == "CPU-F64-1T":
                prof, dev = "deterministic_fp32", "cpu"
            elif regime == "GPU-DET-TF32":
                raise SystemExit("GPU-DET-TF32 is diagnostic-only and not exposed as a standard package profile")
            else:
                raise SystemExit(f"unsupported regime {regime!r}")
            jout = out / f"job_{j['job_index']:04d}"
            jout.mkdir(parents=True, exist_ok=True)
            if j["M"] < 2:
                raise SystemExit(f"job {j['job_index']} has M={j['M']} (single-model cross-layout baseline; "
                                 "select a sibling-probe job with M >= 2)")
            ns = argparse.Namespace(
                networks=[j["net"]], group_size=j["M"], arms=["B", "C", "D", "N"],
                epochs=a.epochs or 3, trials=a.trials, channels=a.channels, samples=a.samples,
                gain=0.6, seed=71213 + j["rep"], positive_control=j["lam"],
                expect_identical=False, numerics=prof, device=a.device or dev, out=str(jout),
            )
            rc = npb.run(ns)
            executed.append({"job_index": j["job_index"], "status": "ok" if rc == 0 else f"exit_{rc}", "stage": j["stage"]})
        else:
            jkey = f"{j['realization']}|{j['net']}|{j['group']}"
            if gates is not None:
                info = gates.get("jobs", {}).get(jkey, {})
                if not info.get("eligible", False):
                    raise SystemExit(f"job {jkey} is not eligible according to --gates: {info.get('reasons')}")
            raise SystemExit(
                f"real-data/rehearsal job {jkey} requires a full 31-run training campaign; "
                "run `refits-network` and `matched-network` directly with explicit --numerics and --max-group, "
                "then pass the completed unit folders to `numerics-analyse`."
            )
    units.atomic_json(out / "RERUN_RECEIPT.json", {"workflow": "numerics-rerun", "plan": a.plan, "executed": executed})
    return 0


def run_gates(a) -> int:
    d0 = json.loads(Path(a.d0_summary).read_text(encoding="utf-8"))
    coh: dict[tuple[str, str], dict] = {}
    if a.noise_share:
        rows = units.read_tsv(a.noise_share)
        for net in NETS:
            for g in GROUPS:
                sub = [r for r in rows if r.get("net") == net and r.get("group") == g and r.get("in_gate") == "True"]
                above = [f"{r['route']} {r['arm']}: {float(r['rho_gate']):.3f}" for r in sub if float(r["rho_gate"]) > a.rho_limit]
                comp = {r: True for r, n, _ in REHEARSAL if n == net} if a.assume_rehearsal_complete else {}
                coh[(net, g)] = {
                    "complete": comp,
                    "evaluated": len(sub) == 6,
                    "max_rho": max((float(r["rho_gate"]) for r in sub), default=None),
                    "max_rho_boot_hi": max((float(r["rho_gate_boot_hi"]) for r in sub), default=None),
                    "cells_above_limit": above,
                }
    if a.rehearsal_root:
        rroot = Path(a.rehearsal_root)
        for net in NETS:
            for g in GROUPS:
                entry = coh.setdefault((net, g), {"complete": {}, "evaluated": False, "max_rho": None, "max_rho_boot_hi": None, "cells_above_limit": []})
                comp = {}
                for rz, n, cnt in REHEARSAL:
                    if n != net:
                        continue
                    folder = rroot / rz / net / g
                    comp[rz] = folder.is_dir() and len(list(folder.glob("unit_*.npz"))) >= cnt
                entry["complete"] = comp
    res = {"workflow": "numerics-gates", "rho_limit": a.rho_limit, **decide_gates(d0, coh)}
    units.atomic_json(a.out, res)
    n_elig = sum(v["eligible"] for v in res["jobs"].values())
    print(f"gates evaluated; eligible jobs: {n_elig}/{len(res['jobs'])}")
    return 0


def run_analyse(a) -> int:
    rz_map: dict[str, Path] = {}
    for spec in a.realization:
        if "=" not in spec:
            raise SystemExit(f"--realization {spec!r}: expected LABEL=DIR")
        lab, folder = spec.split("=", 1)
        p = Path(folder)
        if not p.is_dir():
            raise FileNotFoundError(str(p))
        rz_map[lab] = p
    res = analyse_d1(rz_map, a.net, a.group, n_boot=a.n_boot, noise_limit=a.noise_limit)
    out = Path(a.out)
    units.atomic_tsv(out / "D1_DETECTIONS.tsv", res["detections"], ("detections and guards per realization",))
    if res["prediction_agreement"]:
        units.atomic_tsv(out / "D1_PREDICTION_AGREEMENT.tsv", res["prediction_agreement"], ("pairwise held-out prediction agreement",))
    if res["noise_share"]:
        units.atomic_tsv(out / "D1_NOISE_SHARE.tsv", res["noise_share"], ("pairwise execution-noise share rho",))
    units.atomic_json(out / "D1_SUMMARY.json", res["summary"])
    print(f"D1 analyse {a.net}/{a.group}: {len(rz_map)} realizations, {res['summary']['participants']} participants, "
          f"noise rows above {a.noise_limit}: {res['summary']['noise_rows_above_limit']}")
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("numerics-rerun", help="job matrix, dry-run and targeted execution for numerical-repeatability campaign",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--plan", choices=("matrix", "d0-cpu", "d0", "rehearsal", "bgate", "d1", "d1-cond", "all"), default="matrix")
    p.add_argument("--execute", action="store_true", help="actually run targeted jobs (default is dry-run)")
    p.add_argument("--job-index", nargs="+", type=int, default=None)
    p.add_argument("--realization", nargs="+", default=None)
    p.add_argument("--net", nargs="+", choices=NETS, default=None)
    p.add_argument("--group", nargs="+", choices=tuple(GROUPS), default=None)
    p.add_argument("--stage", nargs="+", default=None)
    p.add_argument("--gates", default=None, help="GATES.json required before executing d1/d1-cond")
    p.add_argument("--allow-ungated", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=0, help="override probe epochs when executing synthetic jobs")
    p.add_argument("--trials", type=int, default=60)
    p.add_argument("--channels", type=int, default=4)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_rerun)

    p = sub.add_parser("numerics-gates", help="evaluate v2 D/H repeatability gates and job eligibility -> GATES.json",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--d0-summary", required=True, help="D0_SUMMARY.json")
    p.add_argument("--noise-share", default=None, help="SYNTHETIC_NOISE_SHARE.tsv")
    p.add_argument("--rehearsal-root", default=None, help="root folder holding <REALIZATION>/<NET>/<GROUP>/unit_*.npz")
    p.add_argument("--assume-rehearsal-complete", action="store_true")
    p.add_argument("--rho-limit", type=float, default=DEFAULT_NOISE_LIMIT)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_gates)

    p = sub.add_parser("numerics-analyse", help="compare 31-run network realizations (detections, agreement, noise share)",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--realization", nargs="+", required=True, metavar="LABEL=DIR")
    p.add_argument("--net", choices=NETS, required=True)
    p.add_argument("--group", choices=tuple(GROUPS), required=True)
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--noise-limit", type=float, default=DEFAULT_NOISE_LIMIT)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_analyse)
