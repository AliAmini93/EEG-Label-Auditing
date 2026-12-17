"""Matched-refit audit comparison: per-participant decisions, paired contrasts, detection tables and controls.

Reads complete units only (cohort aggregates are written; no participant-level output):
  refits            refits-classical units of Dreyer2023 (refit 0, LD refits, stored q = 0.5 refits)
  refits_mlp        refits-classical --decoders TSMLP units (optional; adds TS+MLP on G500/W500)
  matched           matched-classical units (IRL 5-20, PERM-F, PERM-RF, parity refits)
  network_refits    refits-network units (all four routes; refit 0, LD 1-10, q = 0.5 refits 1-2)
  matched_network   matched-network --arms main units;  matched_network_ld10: --arms ld10 units (contingency)
  network_refits_seed1000, copies: optional (seed dependence of the LD decisions; HS-Stroke IRL units)
Parity gates first: classical parity refits must equal the stored refits (>= 99.9 % identical predictions, relative
score difference <= 1e-5); the network LD source per network is 'stored' if the in-batch LD1-2/IRL1-2 refits agree
with the stored ones (EEGNet >= 0.99, ShallowConvNet >= 0.98 for every route), else 'refit' (needs --arms ld10).
Primary family: N2000, k = 10, LD against IRL and PERM-F, Holm over 14 McNemar p values; paired difference interval
Newcombe (1998) method 10 (matched.paired; --newcombe-method 8 reproduces the legacy interval of the first analysis).
--sensitivity ra1 adds the post-outcome RA-1 family (LD scored with HTc against IRL with rho, Holm over 7) and the E1-P
LD-IRL p values adjusted within those 7 (descriptive); `contrast-table` turns the output into the RA-1 table.
--sensitivity census adds the RA-5 edge-case census; --sensitivity parity-strata the RA-6 network parity by max_group.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import contrasts
from .. import designs as sd
from .. import ra
from .. import matched as e1
from .. import runtime, scoring, stats, units
from ..recovery import select_epochs

FIVE = ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN")
NETS = ("EEGNet", "Shallow")
CLASSICAL = {"W500": "G500", "N2000": "G2000", "Sout": "Sin"}
NETWORK = {"W500": "G500", "N2000": "G2000", "S": "S0"}
DECS = {"G500": FIVE + ("TSMLP",), "W500": FIVE + ("TSMLP",), "G2000": FIVE, "N2000": FIVE, "Sin": ("TSLR",), "Sout": ("TSLR",)}
K_CLASSICAL, K_NETWORK = (2, 4, 10, 20), (2, 4, 10)
ARMS = ("LD", "LD_HTc", "IRL", "IRL_HTc", "IRL_orig", "PERMF", "PERMF_orig", "PERMRF")
STORED_NET = {"G500": "network_refits", "W500": "network_refits", "G2000": "network_refits", "N2000": "network_refits"}
THRESH = {"EEGNet": 0.99, "Shallow": 0.98}
DIRS: dict[str, list[str]] = {}


def npz(key: str, pid: int) -> dict:
    """Unit of one participant from the directory (or directories, merged) registered under key."""
    out = {}
    for d in DIRS[key]:
        f = units.unit_path(d, pid)
        if f.exists():
            u = units.load(f)
            clash = [k for k in u if k in out and k.endswith(("__pred", "__score", "__predep")) and not np.array_equal(out[k], u[k])]
            if clash:
                raise RuntimeError(f"{key}: key {clash[0]} differs between the merged directories")
            out.update(u)
    if not out:
        raise FileNotFoundError(f"no {key} unit for participant {pid}")
    return out


def _files(key: str) -> list[Path]:
    """One file per participant over the directories registered under key ([] if the optional input was not given;
    FileNotFoundError if a given directory is absent or holds no unit files)."""
    if not DIRS.get(key):
        return []
    return sorted({f.name: f for f in units.unit_files(DIRS[key], key)}.values(), key=lambda f: f.name)


def unpack(packed: np.ndarray, n_w: int) -> np.ndarray:
    return np.unpackbits(packed, axis=-1, count=n_w).astype(bool)


def ld_ir_pm(S_ld, B_ld, S_irl, B_irl, S_pf, B_pf, S_rf, B_rf, c0) -> dict:
    out = {}
    if S_ld is not None:
        out["LD"] = e1.rr_runs(S_ld, B_ld)
        out["LD_HTc"] = e1.htc_runs(S_ld, B_ld, 0.05, c0)
    if S_irl is not None:
        out["IRL"] = e1.assigned_runs(S_irl, B_irl)
        out["IRL_HTc"] = e1.htc_runs(S_irl, B_irl, 0.5, c0)
        out["IRL_orig"] = e1.rr_runs(S_irl, B_irl)
    if S_pf is not None:
        out["PERMF"] = e1.assigned_runs(S_pf, B_pf)
        out["PERMF_orig"] = e1.rr_runs(S_pf, B_pf)
    if S_rf is not None:
        out["PERMRF"] = e1.assigned_runs(S_rf, B_rf)
    return out


def classical_participant(pid: int) -> dict:
    c1 = npz("refits", pid)
    mlp = npz("refits_mlp", pid) if "refits_mlp" in DIRS else None
    new = npz("matched", pid)
    y = c1["y"].astype(np.int64)
    z = new["perm_z"].astype(np.int64)
    out = {}
    for tag, decs in DECS.items():
        decs = tuple(d for d in decs if d != "TSMLP" or mlp is not None)
        trial = c1[f"{tag}__trial"].astype(np.int64)
        for d in decs:
            st = mlp if d == "TSMLP" else c1
            S = scoring.unit_scores(st[f"{tag}__{d}__pred"], y, trial)
            dose, flip = st["dose"], st["flip"].astype(bool)
            ld, q5 = np.flatnonzero(np.isclose(dose, 0.05)), np.flatnonzero(np.isclose(dose, 0.5))
            S_irl, B_irl = S[q5], flip[q5]
            if f"irl__{tag}__{d}__pred" in new:
                S_irl = np.vstack([S_irl, scoring.unit_scores(new[f"irl__{tag}__{d}__pred"], y, trial)])
                B_irl = np.vstack([B_irl, new["irl_flip"].astype(bool)])
            pf, rf = new[f"permf__{tag}__{d}__pred"], new[f"permrf__{tag}__{d}__pred"]
            Bp = z[:pf.shape[0]] != y[None, :]
            Br = z[:rf.shape[0]] != y[None, :]
            out["classical", tag, d] = ld_ir_pm(S[ld], flip[ld], S_irl, B_irl, scoring.unit_scores(pf, y, trial), Bp,
                                                scoring.unit_scores(rf, y, trial), Br, S[0])
    return out


def network_participant(pid: int, ld_source: dict) -> dict:
    new = npz("matched_network", pid)
    names = json.loads(str(new["run_names"]))
    irl_rows = [names.index(f"IRL{i}") for i in range(1, 11)]
    pm_rows = [names.index(f"PERM{i}") for i in range(1, 11)]
    y = new["y"].astype(np.int64)
    B_irl = new["irl_flip"].astype(bool)[:10]
    z = new["perm_z"].astype(np.int64)[:10]
    B_pm = z != y[None, :]
    refit = {n: npz("matched_network_ld10", pid) for n in NETS if ld_source.get(n) == "refit"}
    out = {}
    for tag in ("G500", "W500", "G2000", "N2000"):
        st = npz(STORED_NET[tag], pid)
        trial, fold = st[f"{tag}__trial"].astype(np.int64), st[f"{tag}__fold"].astype(np.int64)
        dose, flip = st["dose"], st["flip"].astype(bool)
        ld = np.flatnonzero(np.isclose(dose, 0.05))
        for n in NETS:
            S = scoring.unit_scores(st[f"{tag}__{n}__pred"], y, trial)
            if n in refit:
                S_ld = scoring.unit_scores(refit[n][f"{tag}__{n}__pred"], y, trial)
                B_ld = refit[n]["ld_flip"].astype(bool)[:10]
            else:
                S_ld, B_ld = S[ld], flip[ld]
            Snew = scoring.unit_scores(new[f"{tag}__{n}__pred"], y, trial)
            out["network", tag, n] = ld_ir_pm(S_ld, B_ld, Snew[irl_rows], B_irl, Snew[pm_rows], B_pm, None, None, S[0])
            if tag == "G500":                                       # S path and its leave-own-trial-out reference
                n_w = trial.size
                P_st = unpack(st[f"{tag}__{n}__predep"], n_w)                         # (E, 13, n_w)
                a_st = (y[trial][None, :] ^ flip[:, trial].astype(np.int64))
                s_st, s0_st = select_epochs(P_st, a_st, fold, trial)
                P_new = unpack(new[f"{tag}__{n}__predep"], n_w)
                lab = {nm: None for nm in names}
                rows_lab = np.zeros((len(names), y.size), dtype=np.int64)
                for i, nm in enumerate(names):
                    if nm.startswith("LD"):
                        rows_lab[i] = y ^ new["ld_flip"][int(nm[2:]) - 1].astype(np.int64)
                    elif nm.startswith("IRL"):
                        rows_lab[i] = y ^ B_irl[int(nm[3:]) - 1].astype(np.int64)
                    else:
                        rows_lab[i] = z[int(nm[4:]) - 1]
                del lab
                s_new, s0_new = select_epochs(P_new, rows_lab[:, trial], fold, trial)
                if n in refit:
                    P_rf = unpack(refit[n][f"{tag}__{n}__predep"], n_w)
                    a_rf = (y[trial][None, :] ^ refit[n]["ld_flip"][:10][:, trial].astype(np.int64))
                    s_ld, s0_ld = select_epochs(P_rf, a_rf, fold, trial)
                else:
                    s_ld, s0_ld = s_st[ld], s0_st[ld]
                for cell, s_all0, s_ldp, s_newp in (("S", s_st[0], s_ld, s_new), ("S0", s0_st[0], s0_ld, s0_new)):
                    c0 = scoring.unit_scores(s_all0[None, :], y, trial)[0]
                    Sl = scoring.unit_scores(s_ldp, y, trial)
                    Sn = scoring.unit_scores(s_newp, y, trial)
                    out["network", cell, n] = ld_ir_pm(Sl, B_ld, Sn[irl_rows], B_irl, Sn[pm_rows], B_pm, None, None, c0)
    return out


def oracle(per: dict, fam: str, path: str, ref: str, d: str) -> np.ndarray | None:
    a, b = per.get((fam, path, d), {}).get("PERMF"), per.get((fam, ref, d), {}).get("PERMF")
    if a is None or b is None:
        return None
    m = min(a.size, b.size)
    return a[:m] - b[:m]


def gather(parts: dict, fam: str, tag: str, d: str, arm: str, k: int):
    """Decisions of every participant that has the arm with at least k runs (others counted as missing)."""
    decs, missing = {}, 0
    for pid, per in parts.items():
        v = per.get((fam, tag, d), {}).get(arm)
        if v is None or v.size < k:
            missing += 1
            continue
        decs[pid] = e1.decide(v, k)
    return decs, missing


def contrast_block(parts, fam, path, ref, d, arm_a, arm_b, k) -> dict:
    da, ma = gather(parts, fam, path, d, arm_a, k)
    db, mb = gather(parts, fam, path, d, arm_b, k)
    common = sorted(set(da) & set(db))
    if not common:
        return {"k": k, "A": arm_a, "B": arm_b, "participants": 0, "note": "no participant has both arms at this k"}
    ga, _ = gather(parts, fam, ref, d, arm_a, k)
    gb, _ = gather(parts, fam, ref, d, arm_b, k)
    out = {"k": k, "A": arm_a, "B": arm_b, "participants": len(common), "dropped_missing": len(set(da) ^ set(db)) + min(ma, mb),
           "primary": _paired([da[p]["detect"] for p in common], [db[p]["detect"] for p in common]),
           "bound": _paired([da[p]["detect_bound"] for p in common], [db[p]["detect_bound"] for p in common]),
           "undefined_A": int(sum(da[p]["status"] != "ok" for p in common)), "undefined_B": int(sum(db[p]["status"] != "ok" for p in common)),
           "guard_A": e1.guard(list(ga.values())) if ga else None, "guard_B": e1.guard(list(gb.values())) if gb else None,
           "guard_A_bound": e1.guard(e1.with_bound(list(ga.values()))) if ga else None,
           "guard_B_bound": e1.guard(e1.with_bound(list(gb.values()))) if gb else None}
    return out


def family(parts, items: list[tuple], k: int, label: str) -> dict:
    """items: (fam, path, ref, decoder, arm_a, arm_b). Holm over the McNemar p values; classification primary/bound."""
    blocks = {f"{fam}|{path}|{d}|{a}-{b}": contrast_block(parts, fam, path, ref, d, a, b, k) for fam, path, ref, d, a, b in items}
    blocks = {key: blk for key, blk in blocks.items() if blk["participants"] > 0}
    hp = stats.holm({key: blk["primary"]["mcnemar_p"] for key, blk in blocks.items()})
    hb = stats.holm({key: blk["bound"]["mcnemar_p"] for key, blk in blocks.items()})
    for key, blk in blocks.items():
        blk["holm_p"] = hp[key]
        blk["holm_p_bound"] = hb[key]
        blk["classification"] = e1.classify(blk["primary"], hp[key], blk["guard_A"], blk["guard_B"])
        blk["classification_bound"] = e1.classify(blk["bound"], hb[key], blk["guard_A_bound"], blk["guard_B_bound"])
        blk["degenerate_sensitive"] = blk["classification"] != blk["classification_bound"]
    return {"label": label, "k": k, "m": len(blocks), "contrasts": blocks}


def det_table(parts, fam, tags, ks) -> dict:
    out = {}
    for tag in tags:
        decs_tag = DECS.get(tag, NETS) if fam == "classical" else NETS
        for d in decs_tag:
            for arm in ARMS:
                for k in ks:
                    dd, miss = gather(parts, fam, tag, d, arm, k)
                    if not dd:
                        continue
                    cd = e1.cohort_detection(list(dd.values()))
                    co = e1.cohort_null(list(dd.values()))
                    out[f"{fam}|{tag}|{d}|{arm}|k{k}"] = {
                        "n": cd["n"], "missing": miss, "detected": cd["detected"], "rate": cd["rate"], "cp95": cd["cp95"],
                        "rate_bound": cd["rate_bound"], "undefined": cd["undefined"], "runs_dropped": cd["runs_dropped_total"],
                        "cohort_mean_stat": co["mean"], "cohort_ci95": [co["lo"], co["hi"]], "cohort_p_greater": co["p_greater"],
                        "cohort_detects": bool(co["p_greater"] < 0.05)}
    return out


def hsstroke() -> dict:
    out = {}
    cells: dict = {}
    for f in _files("copies"):
        with np.load(f, allow_pickle=False) as z:
            y, dose = z["y"].astype(np.int64), z["dose"]
            q5 = np.flatnonzero(np.isclose(dose, 0.5))
            for key in [k for k in z.files if k.endswith("__pred")]:
                tag, unit, d = key.split("__")[:3]
                B = z[f"flip__{unit}"].astype(bool)[q5]
                S = scoring.unit_scores(z[key][q5], y, np.arange(y.size))
                cells.setdefault(f"{tag}|{unit}|{d}", []).append(float(e1.assigned_runs(S, B).mean()))
    for k, v in cells.items():
        out[k] = stats.one_sided(v)
    out["note"] = "k = 2 runs at q = 0.5; rows scored; cohort level only (descriptive)"
    return out


def structural() -> dict:
    """Shared-unit structure (A4a) from stored fold/trial arrays and window offsets; label-dependent steps (A4b) from
    the route definitions (constant)."""
    off_idx = {t: np.asarray(sd.PIPELINE_OFFSETS[t][0]) for t in ("G500", "W500", "G2000", "N2000", "Sin", "Sout")}
    flags = {t: {"shared_unit": 0, "shared_samples": 0} for t in off_idx}
    n = 0
    for f in _files("refits"):
        n += 1
        with np.load(f, allow_pickle=False) as z:
            for t in off_idx:
                trial, fold = z[f"{t}__trial"].astype(np.int64), z[f"{t}__fold"].astype(np.int64)
                off = np.tile(off_idx[t], trial.size // off_idx[t].size)
                su = ss = False
                for tr in np.unique(trial):
                    m = np.flatnonzero(trial == tr)
                    if np.unique(fold[m]).size > 1:
                        su = True
                        for i in m:
                            for j in m:
                                if fold[i] != fold[j] and abs(off[i] - off[j]) < 4:     # 0.5-s steps; 2-s window = 4 steps
                                    ss = True
                flags[t]["shared_unit"] += int(su)
                flags[t]["shared_samples"] += int(ss)
    a4b = {"G500": False, "W500": False, "G2000": False, "N2000": False, "Sin": False, "Sout": True, "S": True, "S0": True}
    why = {"Sout": "supervised feature selection on all windows' labels, including test", "S": "epoch chosen on the test fold's labels",
           "S0": "epoch chosen on the other test trials' labels (own label excluded)"}
    return {"participants": n, "A4a": flags, "A4a_networks": "same folds as the classical pipelines (G500/W500/G2000/N2000); S and S0 use G500 folds",
            "A4b": a4b, "A4b_reasons": why}


def seed_check() -> dict:
    out = {}
    for tag in ("G500", "W500", "S"):
        for n in NETS:
            det = {}
            for spec in ("network_refits", "network_refits_seed1000"):
                for pid in sorted({int(f.stem.split("_")[1]) for f in _files(spec)}):
                    z = npz(spec, pid)                  # merged over the directories registered under spec
                    y, dose, flip = z["y"].astype(np.int64), z["dose"], z["flip"].astype(bool)
                    ld = np.flatnonzero(np.isclose(dose, 0.05))
                    t = "G500" if tag == "S" else tag
                    trial, fold = z[f"{t}__trial"].astype(np.int64), z[f"{t}__fold"].astype(np.int64)
                    if tag == "S":
                        P = unpack(z[f"G500__{n}__predep"], trial.size)
                        s, _ = select_epochs(P, y[trial][None, :] ^ flip[:, trial].astype(np.int64), fold, trial)
                        S = scoring.unit_scores(s, y, trial)
                    else:
                        S = scoring.unit_scores(z[f"{t}__{n}__pred"], y, trial)
                    det.setdefault(spec, {})[pid] = e1.decide(e1.rr_runs(S[ld], flip[ld]), 10)["detect"]
            common = sorted(set(det["network_refits"]) & set(det["network_refits_seed1000"]))
            a = [det["network_refits"][p] for p in common]
            b = [det["network_refits_seed1000"][p] for p in common]
            out[f"{tag}|{n}"] = {"n": len(common), "rate_seed0": float(np.mean(a)), "rate_seed1000": float(np.mean(b)),
                                 "agreement": float(np.mean(np.asarray(a) == np.asarray(b))), "kappa": e1.kappa(a, b),
                                 "both": int(np.sum(np.asarray(a) & np.asarray(b))), "only_one_seed": int(np.sum(np.asarray(a) ^ np.asarray(b)))}
    return out


def cost() -> dict:
    out = {"classical": {}, "network": {}}
    tm = {}
    for f in _files("matched"):
        with np.load(f, allow_pickle=False) as z:
            m = json.loads(str(z["__meta__"]))
        for k, v in m["timing"].items():
            tm.setdefault(k, []).append(v)
    runs = {"fixed_folds_36_runs_cpu_s": 36, "permrf_10_runs_cpu_s": 10, "mlp_8_runs_cpu_s": 8, "parity_7_runs_cpu_s": 7}
    for k, v in tm.items():
        out["classical"][k] = {"participants": len(v), "cpu_seconds_total": float(np.sum(v)),
                               "cpu_seconds_per_run_per_participant": float(np.mean(v) / runs[k])}
    wall = []
    for f in _files("matched_network"):
        with np.load(f, allow_pickle=False) as z:
            wall.append(json.loads(str(z["__meta__"]))["unit_wall_seconds"])
    if wall:
        out["network"] = {"participants": len(wall), "gpu_wall_seconds_total": float(np.sum(wall)),
                          "gpu_seconds_per_run_per_participant_all_4_pipelines_2_networks": float(np.mean(wall) / 22)}
    return out



def parity_classical() -> dict:
    out, ok = {}, True
    checked = 0
    for f in _files("matched"):
        new = units.load(f)
        if not json.loads(str(new["__meta__"]))["parity"]:
            continue
        checked += 1
        pid = int(f.stem.split("_")[1])
        c1 = npz("refits", pid)
        mlp = npz("refits_mlp", pid) if "refits_mlp" in DIRS else None
        for key in [k for k in new if k.startswith("parity__") and k.endswith("__pred")]:
            _, tag, d, _ = key.split("__")
            if d == "TSMLP" and mlp is None:
                continue
            st = mlp if d == "TSMLP" else c1
            dose = st["dose"]
            rows = [0] + list(np.flatnonzero(np.isclose(dose, 0.05))[:2]) + list(np.flatnonzero(np.isclose(dose, 0.5))[:4])
            ps, ss = st[f"{tag}__{d}__pred"][rows], st[f"{tag}__{d}__score"][rows].astype(np.float64)
            pn, sn = new[key], new[key.replace("__pred", "__score")].astype(np.float64)
            agree = float((ps == pn).mean())
            rel = float(np.max(np.abs(ss - sn)) / max(np.max(np.abs(ss)), 1e-12))
            cell = out.setdefault(f"{tag}|{d}", {"agreement_min": 1.0, "max_rel_score_diff": 0.0, "bitwise_all": True, "participants": 0})
            cell["agreement_min"] = min(cell["agreement_min"], agree)
            cell["max_rel_score_diff"] = max(cell["max_rel_score_diff"], rel)
            cell["bitwise_all"] &= bool(np.array_equal(ps, pn) and np.array_equal(st[f"{tag}__{d}__score"][rows], new[key.replace("__pred", "__score")]))
            cell["participants"] += 1
            ok &= agree >= 0.999 and rel <= 1e-5
        del pid
    return {"participants_checked": checked, "cells": out, "pass": bool(ok and checked == 4)}


def parity_network(pilot: bool = False, records: dict | None = None) -> dict:
    """records: optional dict that receives per participant, route, network and arm the identical-prediction counts,
    the per-refit statistic differences and the max_group recorded in the unit (RA-6)."""
    agree, d_ld, d_irl = {}, {}, {}
    files = _files("matched_network")
    for f in files:
        new = units.load(f)
        names = json.loads(str(new["run_names"]))
        mg = units.meta(new).get("params", {}).get("max_group")
        y = new["y"].astype(np.int64)
        for tag in STORED_NET:
            st = npz("network_refits", int(f.stem.split("_")[1]))
            trial = st[f"{tag}__trial"].astype(np.int64)
            dose, flip = st["dose"], st["flip"].astype(bool)
            ld, q5 = np.flatnonzero(np.isclose(dose, 0.05))[:2], np.flatnonzero(np.isclose(dose, 0.5))[:2]
            for n in ("EEGNet", "Shallow"):
                ps = st[f"{tag}__{n}__pred"][np.concatenate([ld, q5])]
                pn = new[f"{tag}__{n}__pred"][[names.index(x) for x in ("LD1", "LD2", "IRL1", "IRL2")]]
                a = agree.setdefault(f"{tag}|{n}", [0, 0])
                a[0] += int((ps == pn).sum())
                a[1] += int(ps.size)
                Ss, Sn = scoring.unit_scores(ps, y, trial), scoring.unit_scores(pn, y, trial)
                dl = e1.rr_runs(Sn[:2], flip[ld]) - e1.rr_runs(Ss[:2], flip[ld])
                di = e1.assigned_runs(Sn[2:], flip[q5]) - e1.assigned_runs(Ss[2:], flip[q5])
                d_ld.setdefault(f"{tag}|{n}", []).extend(dl.tolist())
                d_irl.setdefault(f"{tag}|{n}", []).extend(di.tolist())
                if records is not None:
                    for arm, sl, dv in (("LD", slice(0, 2), dl), ("IRL", slice(2, 4), di)):
                        records.setdefault((tag, n, arm), []).append({"mg": mg, "same": int((ps[sl] == pn[sl]).sum()),
                                                                      "size": int(ps[sl].size), "diff": dv.tolist()})
    cells, src = {}, {}
    for key, (k, m) in agree.items():
        n = key.split("|")[1]
        share = k / m if m else float("nan")
        dl, di = np.asarray(d_ld[key]), np.asarray(d_irl[key])
        cells[key] = {"agreement": share, "threshold": THRESH[n], "pass": bool(share >= THRESH[n]),
                      "LD_rr_diff_mean": float(np.nanmean(dl)), "LD_rr_diff_max_abs": float(np.nanmax(np.abs(dl))),
                      "IRL_rho_diff_mean": float(np.mean(di)), "IRL_rho_diff_max_abs": float(np.max(np.abs(di)))}
    for n in ("EEGNet", "Shallow"):
        ks = [k for k in cells if k.endswith(n)]
        src[n] = "stored" if ks and all(cells[k]["pass"] for k in ks) else "refit"
    out = {"participants": len(files), "cells": cells, "ld_source": src}
    if pilot:
        out["pilot_stop"] = bool(any(c["agreement"] < 0.95 for c in cells.values()))
    return out



METHOD = 10


def _paired(da, db) -> dict:
    return e1.paired(da, db, method=METHOD)


def analyse(ld_source: dict | None = None, parity_gate: bool = True, sensitivity: tuple = ()) -> dict:
    runtime.quiet_known_warnings()
    clock = runtime.Clock()
    par = {"classical": parity_classical()}
    if parity_gate and not par["classical"]["pass"]:
        c = par["classical"]
        why = (f"{c['participants_checked']} parity units found, the gate needs 4" if c["participants_checked"] != 4
               else "parity refits differ from the stored refits")
        raise SystemExit(f"STOP: classical parity gate not passed ({why}); --no-parity-gate skips it")
    rec6: dict = {}
    if "matched_network" in DIRS:
        par["network"] = parity_network(records=rec6 if "parity-strata" in sensitivity else None)
    ld_src = ld_source or par.get("network", {}).get("ld_source", {})
    ids = [int(f.stem.split("_")[1]) for f in _files("matched")]
    net_ids = {int(f.stem.split("_")[1]) for f in _files("matched_network")}
    parts: dict[int, dict] = {}
    for pid in ids:
        per = classical_participant(pid)
        if pid in net_ids:
            per.update(network_participant(pid, ld_src))
        parts[pid] = per
    res = {"label": "matched-refit audit comparison", "participants": len(parts), "network_participants": len(net_ids & set(ids)),
           "ld_source_networks": ld_src, "newcombe_method": METHOD, "parity": par}
    prim = [("classical", "N2000", "G2000", d, "LD", b) for d in FIVE for b in ("IRL", "PERMF")]
    if net_ids:
        prim += [("network", "N2000", "G2000", n, "LD", b) for n in NETS for b in ("IRL", "PERMF")]
    res["E1_P_primary_k10"] = family(parts, prim, 10, f"primary family: N2000, k = 10, Holm over {len(prim)}")
    res["S2_primary_contrasts_k4"] = family(parts, prim, 4, f"secondary: the primary contrasts at k = 4 (Holm over {len(prim)})")
    res["S2_classical_k20"] = family(parts, [x for x in prim if x[0] == "classical"], 20, "secondary: classical at k = 20 (Holm over 10)")
    s8 = [("classical", "N2000", "G2000", d, "LD_HTc", "IRL_HTc") for d in FIVE] + \
         ([("network", "N2000", "G2000", n, "LD_HTc", "IRL_HTc") for n in NETS] if net_ids else [])
    res["S8_common_statistic_HTc_k10"] = family(parts, s8, 10, f"S8: LD and IRL with per-run HTc(c_i), same rule; N2000 k = 10, Holm over {len(s8)}")
    if "ra1" in sensitivity:                       # post-outcome sensitivity family; the frozen families above are unchanged
        ra1 = contrasts.ra1_items(bool(net_ids))
        e1p_irl = {k: b["primary"]["mcnemar_p"] for k, b in res["E1_P_primary_k10"]["contrasts"].items() if k.endswith("LD-IRL")}
        res["RA1_post_outcome"] = {
            "label": "RA-1 (defined after the outcomes): LD scored with per-run HTc against IRL with native rho; not a frozen family",
            "family": family(parts, ra1, 10, f"RA-1: LD (per-run HTc, baseline A0) vs IRL (native rho); N2000 k = 10, Holm over {len(ra1)}"),
            "E1P_LD_IRL_holm_within_7_descriptive": stats.holm(e1p_irl)}
    for pid, per in parts.items():
        for fam, path_map, decs in (("classical", CLASSICAL, None), ("network", NETWORK, NETS)):
            for path, ref in path_map.items():
                for d in (decs or DECS[path]):
                    o = oracle(per, fam, path, ref, d)
                    if o is not None:
                        per.setdefault((fam, path, d), {})["PERMF_ORACLE"] = o
    s9 = [("classical", "N2000", "G2000", d, "LD", "PERMF_ORACLE") for d in FIVE] + \
         ([("network", "N2000", "G2000", n, "LD", "PERMF_ORACLE") for n in NETS] if net_ids else [])
    res["S9_oracle_permf_k10"] = family(parts, s9, 10, "S9: LD against ORACLE-calibrated PERM-F (not available to a real auditor); N2000 k = 10")
    s1 = [(f, p, r, d, "LD", b) for f, pm in (("classical", {"W500": "G500", "Sout": "Sin"}), ("network", {"W500": "G500", "S": "S0"}))
          for p, r in pm.items() for d in (DECS[p] if f == "classical" else NETS) for b in ("IRL", "PERMF")
          if f == "classical" or net_ids]
    res["S1_strong_and_selection_paths"] = {f"k{k}": family(parts, [x for x in s1 if not (x[3] == "TSMLP" and k > 4)], k, f"S1 at k = {k}")
                                            for k in (2, 4, 10)}
    res["detection_table_classical"] = det_table(parts, "classical", ("G500", "W500", "G2000", "N2000", "Sin", "Sout"), K_CLASSICAL)
    if net_ids:
        res["detection_table_network"] = det_table(parts, "network", ("G500", "W500", "G2000", "N2000", "S", "S0"), K_NETWORK)
    s3 = {}
    for tag in ("G500", "G2000", "Sin"):
        for d in DECS[tag]:
            have = [p for p in parts if ("classical", tag, d) in parts[p] and "PERMRF" in parts[p][("classical", tag, d)]]
            if not have:
                continue
            pf = [parts[p][("classical", tag, d)]["PERMF"][:10].mean() for p in have]
            rf = [parts[p][("classical", tag, d)]["PERMRF"][:10].mean() for p in have]
            s3[f"classical|{tag}|{d}"] = {"PERMF_null_mean": stats.mean_ci(pf), "PERMRF_null_mean": stats.mean_ci(rf),
                                          "PERMF_minus_PERMRF": stats.mean_ci(np.asarray(pf) - np.asarray(rf)),
                                          "runs_used": int(min(10, parts[have[0]][("classical", tag, d)]["PERMRF"].size))}
    for tag in ("G500", "G2000", "S0"):
        for n in NETS:
            pf = [parts[p][("network", tag, n)]["PERMF"].mean() for p in parts if ("network", tag, n) in parts[p]]
            if pf:
                s3[f"network|{tag}|{n}"] = {"PERMF_null_mean": stats.mean_ci(pf)}
    res["S3_permutation_nulls"] = s3
    res["S6_structural_A4"] = structural()
    if "copies" in DIRS:
        res["S7_hsstroke_irl_units"] = hsstroke()
    if "network_refits_seed1000" in DIRS:
        res["S10_seed_dependence_LD"] = seed_check()
    res["S5_cost"] = cost()
    if "census" in sensitivity:                    # RA-5 (post-outcome): edge cases of every detection-table cell
        rows, absent = [], []
        for fam, tags, ks in (("classical", ("G500", "W500", "G2000", "N2000", "Sin", "Sout"), K_CLASSICAL),
                              ("network", ("G500", "W500", "G2000", "N2000", "S", "S0"), K_NETWORK)):
            for tag in tags:
                for d in (DECS[tag] if fam == "classical" else NETS):
                    for arm in ARMS:
                        for k in ks:
                            r = ra.census_e1(gather, parts, fam, tag, d, arm, k, e1.guard, tag in ("G500", "G2000", "Sin", "S0"))
                            (rows.append(r) if r else absent.append(f"{fam}|{tag}|{d}|{arm}|k{k}"))
        res["RA5_census_E1"] = {"label": "implementation census (post-outcome); nothing imputed", "rows": rows,
                                "summary": ra.census_summary(rows), "cells_not_available": absent}
    if "parity-strata" in sensitivity and rec6:   # RA-6 (post-outcome, descriptive): parity by realised group size
        mgs = sorted({x["mg"] for v in rec6.values() for x in v}, key=str)
        strata = {"pooled": lambda m: True, **{f"max_group={g}": (lambda m, g=g: m == g) for g in mgs}}
        res["RA6_parity_by_layout"] = {"label": "descriptive; strata follow the recorded max_group of each unit, not randomisation; "
                                                "no causal effect of the group size is estimated",
                                       "participants_by_max_group": {str(g): sum(x["mg"] == g for x in rec6[next(iter(rec6))]) for g in mgs},
                                       "rows": ra.parity_strata(rec6, strata)}
    res["compute"] = {**clock.read(), "device": "cpu"}
    return res


KEYS = ("refits", "refits_mlp", "matched", "network_refits", "matched_network", "matched_network_ld10",
        "network_refits_seed1000", "copies")


def add_parser(sub) -> None:
    p = sub.add_parser("matched-analyse", help="matched-refit comparison (families, detection tables, nulls, controls)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in KEYS:
        p.add_argument("--" + k.replace("_", "-"), nargs="+", default=None, required=k in ("refits", "matched"),
                       metavar="DIR", help=f"unit directory/directories: {k}")
    p.add_argument("--newcombe-method", type=int, choices=(10, 8), default=10,
                   help="paired interval: 10 (default) or 8 (legacy interval of the first analysis)")
    p.add_argument("--ld-source", default="", help='override, e.g. "EEGNet=stored,Shallow=refit"')
    p.add_argument("--no-parity-gate", action="store_true")
    p.add_argument("--sensitivity", nargs="+", choices=("ra1", "census", "parity-strata"), default=(),
                   help="add post-outcome sensitivity outputs (frozen families unchanged): ra1 = LD-HTc vs IRL-rho (RA-1); "
                        "census = edge-case census of the detection tables (RA-5); parity-strata = network parity by recorded "
                        "max_group (RA-6, needs --matched-network)")
    p.add_argument("--out", required=True, help="output JSON (cohort aggregates)")
    p.set_defaults(func=run)


def run(a) -> int:
    global METHOD
    METHOD = a.newcombe_method
    DIRS.clear()
    DIRS.update({k: getattr(a, k) for k in KEYS if getattr(a, k)})
    ld = dict(x.split("=") for x in a.ld_source.split(",")) if a.ld_source else None
    res = analyse(ld, not a.no_parity_gate, tuple(a.sensitivity))
    units.atomic_json(a.out, res)
    for key, blk in res["E1_P_primary_k10"]["contrasts"].items():
        print(f"{key}: diff {blk['primary']['diff']:+.3f} {blk['primary']['newcombe95']} Holm {blk['holm_p']:.3g} -> {blk['classification']}"
              f"{' [degenerate-sensitive]' if blk['degenerate_sensitive'] else ''}")
    return 0
