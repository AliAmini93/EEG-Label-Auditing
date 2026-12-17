"""Exploratory thinning and fold-coupling analyses from saved unit directories (CPU only, cohort aggregates).

Commands:
  thinning-analyse  cohort summaries of thinning unit files (W500/G500, DW/DG, HR/HG), optionally paired with
                    own-label swap units (`--swap`) to compare against E* and MIX.
  thinning-c2s      DEAP network stratified-thinning leak-free control (`control`, C1/C2/C3) and fold-coupling
                    analysis (`fold-coupling`, F1-F4 plus design own-class-share shift).

Draw functions (`stratified_thin_draws`, `foldstrat_thin_draws`, `fold_allocation`) live in `deap_decomposition`
and are verified against stored unit masks in `thinning-c2s`. All analyses are exploratory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import recovery as es
from .. import scoring, stats, units
from . import deap_decomposition as dd

CONTROL = {"W500": "G500", "DW": "DG", "HR": "HG"}
MARGIN = {"lee2019": 0.020, "dreyer2023": 0.020, "hs_stroke": 0.020, "deap": 0.020}
MARGIN_TAU = {"lee2019": 0.020, "dreyer2023": 0.020, "hs_stroke": 0.020, "deap": 0.030}
NETS = ("EEGNet", "Shallow")
C2S_MARGIN = 0.030


def _merge_dirs(dirs: list[str | Path]) -> dict[int, dict]:
    merged: dict[int, dict] = {}
    for f in units.unit_files([str(d) for d in dirs]):
        pid = units.participant_of(f)
        cur = units.load(f)
        m = merged.setdefault(pid, {})
        for k, v in cur.items():
            if k in m and not (m[k].shape == v.shape and np.array_equal(m[k], v)):
                raise RuntimeError(f"key {k} differs across unit directories for the same participant")
        m.update(cur)
    return merged


def _swap_cells(dirs: list[str | Path], q: float) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for d in dirs:
        for pid, u in _merge_dirs([d]).items():
            y, dose, flip = u["y"].astype(np.int64), u["dose"], u["flip"].astype(bool)
            if not np.any(np.isclose(dose, q)):
                continue
            per = out.setdefault(pid, {})
            for key in [k for k in u if k.endswith("__pred")]:
                parts = key.split("__")
                tag, dec = parts[0], parts[1]
                if f"{tag}__trial" in u:
                    trial = u[f"{tag}__trial"].astype(np.int64)
                    per[tag, dec] = es.unit_cell(u[key], y, trial, flip, dose, q)
    return out


def thin_cell(u: dict, tag: str, name: str) -> dict:
    """Thinning quantities of one (pipeline, decoder) for one participant."""
    pred = u[f"{tag}__{name}__pred"].astype(np.int64)
    y, unit = u[f"{tag}__y"].astype(np.int64), u[f"{tag}__unit"].astype(np.int64)
    thin, flip = u[f"{tag}__thin"].astype(bool), u[f"{tag}__flip"].astype(bool)
    keep = np.unpackbits(u[f"{tag}__keep"], axis=-1, count=unit.size).astype(bool)
    if ((pred >= 0) != keep).any():
        raise RuntimeError("scored rows differ from the kept rows handed to the pipeline")
    ok = pred == y[unit][None, :]
    t, f = thin[1:][:, unit] & keep[1:], flip[1:][:, unit]
    a_int, a_flp = ok[1:][t & ~f], ok[1:][t & f]
    rest = ok[1:][~thin[1:][:, unit]]
    mean_or_nan = lambda v: float(v.mean()) if v.size else float("nan")  # noqa: E731
    return {
        "a0": float(ok[0].mean()),
        "a_thin": mean_or_nan(a_int),
        "a_thin_flipped": mean_or_nan(a_flp),
        "tau_thin": mean_or_nan(a_int) - mean_or_nan(a_flp) if (a_int.size and a_flp.size) else float("nan"),
        "a_thin_pooled": mean_or_nan(np.concatenate([a_int, a_flp])),
        "a_rest": mean_or_nan(rest),
        "n_thin_intact": int(a_int.size),
        "n_thin_flipped": int(a_flp.size),
    }


def analyse_thinning(cohort: str, in_dirs: list[str | Path], swap_dirs: list[str | Path] | None = None,
                     swap_dose: float = 0.05, margin: float | None = None) -> dict:
    loaded = _merge_dirs(in_dirs)
    pids = sorted(loaded)
    swap = {p: c for p, c in _swap_cells(swap_dirs, swap_dose).items() if p in loaded} if swap_dirs else {}
    m = margin if margin is not None else MARGIN.get(cohort, 0.020)
    mt = margin if margin is not None else MARGIN_TAU.get(cohort, 0.020)
    res = {"workflow": "thinning-analyse", "cohort": cohort, "status": "exploratory",
           "n_participants": len(pids), "margin": m, "margin_tau": mt, "swap_dose": swap_dose,
           "cells": {}, "control": {}}
    names = sorted({(k.split("__")[0], k.split("__")[1]) for u in loaded.values() for k in u if k.endswith("__pred")})
    for tag, name in names:
        sel = [p for p in pids if f"{tag}__{name}__pred" in loaded[p]]
        cs = [thin_cell(loaded[p], tag, name) for p in sel]
        col = lambda k: np.array([c[k] for c in cs], dtype=np.float64)  # noqa: E731
        if tag in CONTROL.values():
            diff = col("a_thin_pooled") - col("a0")
            ci = stats.mean_ci(diff)
            res["control"][f"{tag}|{name}"] = {
                "n": len(sel), "a0": stats.mean_ci(col("a0")), "a_thin_minus_a0": ci,
                "inside_margin": stats.inside(ci, m), "tau_thin": stats.mean_ci(col("tau_thin")),
                "a_rest_minus_a0": stats.mean_ci(col("a_rest") - col("a0")),
                "scored_rows_thin_per_participant": float((col("n_thin_intact") + col("n_thin_flipped")).mean()),
            }
            continue
        ctl = CONTROL.get(tag)
        if ctl is None:
            continue
        if all(f"{ctl}__{name}__pred" in loaded[p] for p in sel):
            ref = np.array([thin_cell(loaded[p], ctl, name)["a0"] for p in sel])
            ref_src = "control pipeline, run 0 of the thinning run"
        elif all(p in swap and (ctl, name) in swap[p] for p in sel):
            ref = np.array([swap[p][ctl, name]["a0"] for p in sel])
            ref_src = "control pipeline, dose 0 of the label-swap run"
        else:
            continue
        e = col("a_thin") - ref
        ci, ci_tau = stats.mean_ci(e), stats.mean_ci(col("tau_thin"))
        ci_pool = stats.mean_ci(col("a_thin_pooled") - ref)
        out = {
            "n": len(sel), "reference": stats.mean_ci(ref), "reference_source": ref_src,
            "leaky_a0": stats.mean_ci(col("a0")), "inflation": stats.mean_ci(col("a0") - ref),
            "a_thin": stats.mean_ci(col("a_thin")), "a_thin_minus_reference": ci,
            "G_H1_inside_margin": stats.inside(ci, m), "interval_contains_zero": bool(ci["lo"] <= 0 <= ci["hi"]),
            "a_thin_mae": float(np.abs(e).mean()), "a_thin_pooled_minus_reference": ci_pool,
            "a_thin_pooled_mae": float(np.abs(col("a_thin_pooled") - ref).mean()),
            "pooled_inside_margin": stats.inside(ci_pool, m), "tau_thin": ci_tau,
            "G_H3_inside_margin": stats.inside(ci_tau, mt), "a_rest_minus_a0": stats.mean_ci(col("a_rest") - col("a0")),
            "scored_rows_thin_intact_per_participant": float(col("n_thin_intact").mean()),
            "scored_rows_thin_flipped_per_participant": float(col("n_thin_flipped").mean()),
        }
        if all(p in swap and (tag, name) in swap[p] and (ctl, name) in swap[p] for p in sel):
            sw = [swap[p][tag, name] for p in sel]
            ref_s = np.array([swap[p][ctl, name]["a0"] for p in sel])
            est = [scoring.recovery(c["a_cong"], c["a_conf"], c["a0"], c["n_cong"] * c["w"], c["n_conf"] * c["w"]) for c in sw]
            for k in ("E_star", "MIX"):
                v = np.array([x[k] for x in est], dtype=np.float64)
                c2 = stats.mean_ci(v - ref_s)
                out[k] = {"error": c2, "mae": float(np.nanmean(np.abs(v - ref_s))), "interval_contains_zero": bool(c2["lo"] <= 0 <= c2["hi"])}
            out["swap"] = {"tau": stats.mean_ci([c["tau"] for c in sw]), "n_identity_dominated": int(sum(x["dominated"] for x in est)),
                           "flipped_trial_observations_per_participant": float(np.mean([c["n_conf"] for c in sw]))}
            out["abs_bias"] = {"a_thin": abs(ci["mean"]), "E_star": abs(out["E_star"]["error"]["mean"]), "MIX": abs(out["MIX"]["error"]["mean"])}
        res["cells"][f"{tag}|{name}"] = out
    return res


def share_shift(y: np.ndarray, unit: np.ndarray, thin: np.ndarray, keep: np.ndarray, fold: np.ndarray) -> tuple[float, float]:
    """Mean over scored rows of (own-class share in training fold - overall own-class share), for thinned vs other rows."""
    yr = y[unit]
    share_all = np.array([np.mean(yr == 0), np.mean(yr == 1)])
    th, rest = [], []
    for r in range(1, thin.shape[0]):
        for k in np.unique(fold):
            tr, te = keep[r] & (fold != k), keep[r] & (fold == k)
            s1 = float(np.mean(yr[tr] == 1))
            shift = np.where(yr == 1, s1, 1.0 - s1) - share_all[yr]
            t = thin[r][unit]
            th.append(shift[te & t])
            rest.append(shift[te & ~t])
    return float(np.concatenate(th).mean()), float(np.concatenate(rest).mean())


def _endpoints(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rec = [float(np.mean(pred[y == c] == c)) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(pred == y)), float(np.mean(rec))


def _thinned_xy(u: dict, tag: str, name: str):
    pred = u[f"{tag}__{name}__pred"].astype(np.int64)
    y, unit, thin, keep = dd.unpack_masks(u, f"{tag}__")
    t = thin[1:][:, unit] & keep[1:]
    return pred[1:][t], np.broadcast_to(y[unit], t.shape)[t]


def _rest_xy(u: dict, tag: str, name: str):
    pred = u[f"{tag}__{name}__pred"].astype(np.int64)
    y, unit, thin, _ = dd.unpack_masks(u, f"{tag}__")
    t = ~thin[1:][:, unit]
    return pred[1:][t], np.broadcast_to(y[unit], t.shape)[t]


def analyse_c2s_control(swap_dir, dw_dir, dg_dir) -> dict:
    """Stratified-thinning leak-free control (C1, C2, C3)."""
    swap, dw, dg = _merge_dirs([swap_dir]), _merge_dirs([dw_dir]), _merge_dirs([dg_dir])
    pids = sorted(set(swap) & set(dw) & set(dg))
    if not (len(pids) == len(swap) == len(dw) == len(dg) and len(pids) >= 2):
        raise ValueError("participant sets differ or contain fewer than two participants")
    per: dict[str, dict[str, list]] = {n: {} for n in NETS}
    for p in pids:
        s, w, g = swap[p], dw[p], dg[p]
        for k in ("y", "unit", "thin", "keep"):
            if not np.array_equal(w[f"DW__{k}"], g[f"DG__{k}"]):
                raise ValueError(f"{k} differs between DW and DG thinning runs")
        y = s["y"].astype(np.int64)
        y_dg = y[s["DG__trial"].astype(np.int64)]
        for name in NETS:
            ref_acc, ref_bal = _endpoints(s[f"DG__{name}__pred"][0].astype(np.int64), y_dg)
            cw, cg = thin_cell(w, "DW", name), thin_cell(g, "DG", name)
            ew_a, ew_b = _endpoints(*_thinned_xy(w, "DW", name))
            eg_a, eg_b = _endpoints(*_thinned_xy(g, "DG", name))
            if abs(ew_a - cw["a_thin"]) > 1e-12 or abs(eg_a - cg["a_thin"]) > 1e-12:
                raise RuntimeError("thinned-row accuracy disagrees with thin_cell")
            d = per[name]
            for k, v in {
                "C1": eg_a - ref_acc, "C2": ew_a - eg_a, "C3": cg["a0"] - ref_acc,
                "C1_bal": eg_b - ref_bal, "C2_bal": ew_b - eg_b, "DW_thin_minus_ref": ew_a - ref_acc,
                "ref": ref_acc, "DG_thin": eg_a, "DW_thin": ew_a, "DG_rest_minus_run0": cg["a_rest"] - cg["a0"],
            }.items():
                d.setdefault(k, []).append(v)
    res = {"workflow": "thinning-c2s", "mode": "control", "status": "exploratory", "n_participants": len(pids), "networks": {}}
    for name in NETS:
        d = {k: np.asarray(v, dtype=np.float64) for k, v in per[name].items()}
        blk = {k: stats.mean_ci(d[k]) for k in ("ref", "DG_thin", "DW_thin", "DW_thin_minus_ref", "C3", "C1_bal", "C2_bal", "DG_rest_minus_run0")}
        blk["C1_DG_thin_minus_ref"] = {**stats.mean_ci(d["C1"]), "inside_pm_3pp": stats.inside(stats.mean_ci(d["C1"]), C2S_MARGIN)}
        blk["C2_DW_thin_minus_DG_thin"] = {**stats.one_sided(d["C2"], with_t=False, with_less=True),
                                           "inside_pm_3pp": stats.inside(stats.mean_ci(d["C2"]), C2S_MARGIN)}
        res["networks"][name] = blk
    e, s_ = res["networks"]["EEGNet"], res["networks"]["Shallow"]
    res["predictions"] = {
        "1_C1_inside_pm3_both": bool(e["C1_DG_thin_minus_ref"]["inside_pm_3pp"] and s_["C1_DG_thin_minus_ref"]["inside_pm_3pp"]),
        "2_EEGNet_C2_positive": bool(e["C2_DW_thin_minus_DG_thin"]["p_greater"] < 0.05),
        "3_Shallow_C2_inside_pm3": s_["C2_DW_thin_minus_DG_thin"]["inside_pm_3pp"],
    }
    return res


def analyse_c2s_fold_coupling(swap_dir, dw_dir, dg_dir, f_dir, *, verify_draws: bool = True) -> dict:
    """Fold-coupling analysis (F1-F4 plus design own-class-share shift)."""
    swap, dw, g6, gf = _merge_dirs([swap_dir]), _merge_dirs([dw_dir]), _merge_dirs([dg_dir]), _merge_dirs([f_dir])
    pids = sorted(set(swap) & set(dw) & set(g6) & set(gf))
    if not (len(pids) == len(swap) == len(dw) == len(g6) == len(gf) and len(pids) >= 2):
        raise ValueError("participant sets differ or contain fewer than two participants")
    per: dict[str, dict[str, list]] = {n: {} for n in NETS}
    design: dict[str, list] = {}
    for p in pids:
        s, w, g, f = swap[p], dw[p], g6[p], gf[p]
        y = s["y"].astype(np.int64)
        trial_g, fold_g, fold_w = s["DG__trial"].astype(np.int64), s["DG__fold"].astype(np.int64), s["DW__fold"].astype(np.int64)
        yf, uf, tf, kf = dd.unpack_masks(f, "DG__")
        if verify_draws:
            n_seg = uf.size // yf.size
            runs = tf.shape[0] - 1
            d_chk = dd.foldstrat_thin_draws(y, trial_g, fold_g, p, runs=runs, n_seg=n_seg)
            if not (np.array_equal(yf, y) and np.array_equal(uf, trial_g) and np.array_equal(tf, d_chk["thin"]) and np.array_equal(kf, d_chk["keep"])):
                raise ValueError("fold-stratified draws do not match reference folds")
        for k in ("y", "unit", "thin", "keep"):
            if not np.array_equal(w[f"DW__{k}"], g[f"DG__{k}"]):
                raise ValueError(f"{k} differs between DW and DG thinning runs")
        for key, (u, tag, fold) in {"F": (f, "DG", fold_g), "A06_DG": (g, "DG", fold_g), "A03_DW": (w, "DW", fold_w)}.items():
            t_sh, r_sh = share_shift(*dd.unpack_masks(u, f"{tag}__"), fold)
            design.setdefault(f"{key}_thinned", []).append(t_sh)
            if key != "A03_DW":
                design.setdefault(f"{key}_other", []).append(r_sh)
        y_dg = y[trial_g]
        for name in NETS:
            ref_a, ref_b = _endpoints(s[f"DG__{name}__pred"][0].astype(np.int64), y_dg)
            cf, c6, cw = thin_cell(f, "DG", name), thin_cell(g, "DG", name), thin_cell(w, "DW", name)
            ef_a, ef_b = _endpoints(*_thinned_xy(f, "DG", name))
            e6_a, _ = _endpoints(*_thinned_xy(g, "DG", name))
            ew_a, ew_b = _endpoints(*_thinned_xy(w, "DW", name))
            rf_a, _ = _endpoints(*_rest_xy(f, "DG", name))
            r6_a, _ = _endpoints(*_rest_xy(g, "DG", name))
            if max(abs(ef_a - cf["a_thin"]), abs(e6_a - c6["a_thin"]), abs(ew_a - cw["a_thin"]),
                   abs(rf_a - cf["a_rest"]), abs(r6_a - c6["a_rest"])) > 1e-12:
                raise RuntimeError("row accuracies disagree with thin_cell")
            dd_n = per[name]
            for k, v in {
                "F1": ef_a - ref_a, "F2": e6_a - ef_a, "F3": ef_a - rf_a, "F4": ew_a - ef_a,
                "F3_A06": e6_a - r6_a, "F_rest_minus_run0": rf_a - cf["a0"], "F_run0_minus_ref": cf["a0"] - ref_a,
                "F1_bal": ef_b - ref_b, "F4_bal": ew_b - ef_b, "ref": ref_a, "F_thin": ef_a,
                "A06_DG_thin": e6_a, "A03_DW_thin": ew_a,
            }.items():
                dd_n.setdefault(k, []).append(v)
    res = {"workflow": "thinning-c2s", "mode": "fold-coupling", "status": "exploratory", "n_participants": len(pids),
           "design_own_class_share_shift": {k: stats.mean_ci(v) for k, v in design.items()}, "networks": {}}
    for name in NETS:
        d = {k: np.asarray(v, dtype=np.float64) for k, v in per[name].items()}
        blk = {k: stats.mean_ci(d[k]) for k in ("ref", "F_thin", "A06_DG_thin", "A03_DW_thin", "F3_A06",
                                                "F_rest_minus_run0", "F_run0_minus_ref", "F1_bal", "F4_bal")}
        blk["F1_thin_minus_ref"] = {**stats.mean_ci(d["F1"]), "inside_pm_3pp": stats.inside(stats.mean_ci(d["F1"]), C2S_MARGIN)}
        blk["F2_A06_minus_F"] = stats.one_sided(d["F2"], with_t=False, with_less=True)
        blk["F3_thin_minus_rest"] = {**stats.mean_ci(d["F3"]), "inside_pm_3pp": stats.inside(stats.mean_ci(d["F3"]), C2S_MARGIN)}
        blk["F4_DW_minus_F"] = stats.one_sided(d["F4"], with_t=False, with_less=True)
        res["networks"][name] = blk
    e, s_ = res["networks"]["EEGNet"], res["networks"]["Shallow"]
    res["predictions"] = {
        "1_F1_inside_pm3_both": bool(e["F1_thin_minus_ref"]["inside_pm_3pp"] and s_["F1_thin_minus_ref"]["inside_pm_3pp"]),
        "2_EEGNet_F2_positive": bool(e["F2_A06_minus_F"]["p_greater"] < 0.05),
        "3_F3_inside_pm3_both": bool(e["F3_thin_minus_rest"]["inside_pm_3pp"] and s_["F3_thin_minus_rest"]["inside_pm_3pp"]),
        "4_EEGNet_F4_positive": bool(e["F4_DW_minus_F"]["p_greater"] < 0.05),
    }
    return res


def run_thinning(a) -> int:
    res = analyse_thinning(a.cohort, a.units, a.swap or None, swap_dose=a.swap_dose, margin=a.margin)
    units.atomic_json(a.out, res)
    print(f"{res['n_participants']} participants; {len(res['cells'])} leaky cells, {len(res['control'])} control cells")
    return 0


def run_c2s(a) -> int:
    if a.mode == "control":
        res = analyse_c2s_control(a.swap, a.dw, a.dg)
    else:
        if not a.f:
            raise SystemExit("--f is required for --mode fold-coupling")
        res = analyse_c2s_fold_coupling(a.swap, a.dw, a.dg, a.f, verify_draws=not a.no_draw_check)
    units.atomic_json(a.out, res)
    print(f"{a.mode}: n={res['n_participants']}; predictions: {json.dumps(res['predictions'])}")
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("thinning-analyse", help="exploratory: cohort summary of saved thinning units",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--cohort", required=True)
    p.add_argument("--units", nargs="+", required=True, metavar="DIR")
    p.add_argument("--swap", nargs="*", default=None, metavar="DIR", help="optional swap units for E*/MIX and reference")
    p.add_argument("--swap-dose", type=float, default=0.05)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_thinning)

    p = sub.add_parser("thinning-c2s", help="exploratory: DEAP network stratified thinning control and fold-coupling analysis",
                       description=__doc__, formatter_class=fmt)
    p.add_argument("--mode", choices=("control", "fold-coupling"), required=True)
    p.add_argument("--swap", required=True, help="DEAP network swap units (DG dose 0 reference)")
    p.add_argument("--dw", required=True, help="stratified DW thinning units")
    p.add_argument("--dg", required=True, help="stratified DG thinning units")
    p.add_argument("--f", default=None, help="fold-stratified DG thinning units (required for fold-coupling)")
    p.add_argument("--no-draw-check", action="store_true", help="skip re-deriving fold-stratified draw masks")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_c2s)
