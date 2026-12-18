"""Post-outcome sensitivity analyses RA-3 to RA-7 (defined after the outcomes were known; the reported analyses and
their rules are unchanged). RA-1 is in contrasts.py, RA-2 in interval_rules.py.

RA-3  evaluation weighting of the HS-Stroke waveform-flip cells: rows (historical) against distinct waveforms weighted
      once, with three declared A0 clip counts; the classifiers are not retrained (training used the rows with copies).
      The waveform-flip cells stay distinct from the row-flip cells (different intervention unit).
RA-4  A0 clip count of E*: n_conf (historical: rows of the flipped arm pooled over the q refits) against n0 (scored
      rows of the unmodified refit); recovery --a0-clip n0 and compare-verdicts.
RA-5  census of edge cases: empty-arm refits, too few refits, zero-variance decisions (exact 0 and 1e-12), undefined
      p values counted as non-rejection or excluded; nothing is imputed and no denominator is replaced.
RA-6  network parity agreement by realised group size (max_group stratum of the stored units); descriptive only.
RA-7  the E* inventory: 64 rows = 58 distinct cells + 6 nested Lee2019 40-of-54 rows; each row checked against its
      cohort-level source.
E2    decision flags across estimator variants (the "9 of 128" count): every recovery-kind decision of a study under the
      reported variant R and under ARMS_C (centred-HT arm means), counted per study (decision_flags).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import recovery as es
from . import scoring, stats


# ============================================================================================ shared helpers
def dq(x) -> dict:
    """Distribution summary of differences (signed and absolute); undefined values counted separately."""
    x = np.asarray(x, dtype=np.float64)
    n, x = x.size, x[np.isfinite(x)]
    a = np.abs(x)
    if not x.size:
        return {"n": 0, "n_undefined": int(n)}
    return {"n": int(x.size), "n_undefined": int(n - x.size), "signed_mean": float(x.mean()), "signed_median": float(np.median(x)),
            "abs_mean": float(a.mean()), "abs_median": float(np.median(a)), "abs_p95": float(np.percentile(a, 95)),
            "abs_max": float(a.max()), "n_nonzero": int((a > 0).sum())}


def cells_of(part, prefix=()) -> dict:
    """Every per-participant cell (a dict with p_run and rr_runs) in a nested participant structure, keyed by path."""
    out = {}
    if isinstance(part, dict) and "p_run" in part and "rr_runs" in part:
        return {prefix: part}
    if isinstance(part, dict):
        for k, v in part.items():
            out.update(cells_of(v, prefix + (k if isinstance(k, tuple) else (k,))))
    return out


# ==================================================================================================== RA-5
def census_cells(study: str, cell: str, cells: list[dict]) -> dict:
    """Recovery convention: zero tolerance 0.0 in the run test; an undefined p counts as non-rejection (nanmean of p < 0.05)."""
    n = len(cells)
    p = np.array([c["p_run"] for c in cells], dtype=np.float64)
    sds = [(c["rr_runs"].std(ddof=1) if c["rr_runs"].size > 1 else float("nan"), np.asarray(c["rr_runs"])) for c in cells]
    z0 = sum(v.size > 1 and s == 0.0 for s, v in sds)
    z12 = sum(v.size > 1 and not s > 1e-12 * max(1.0, abs(float(v.mean()))) for s, v in sds)
    p12 = np.array([stats.run_test(v, zero_tol=1e-12)[0] for _, v in sds])
    nan = ~np.isfinite(p)
    rej, valid = int((p < 0.05).sum()), int(n - nan.sum())
    return {"scope": "recovery", "study": study, "cell": cell, "arm": "own-label contrast (RR)", "k": int(cells[0]["n_runs"]),
            "n_participants": n, "n_runs_total": int(sum(c["n_runs"] for c in cells)),
            "n_empty_arm_runs": int(sum(c["runs_dropped_empty_arm"] for c in cells)), "n_too_few_runs": int(sum(v.size < 2 for _, v in sds)),
            "n_zero_var_exact": int(z0), "n_zero_var_1e12": int(z12), "delta_zero_tol_count": int(z12 - z0),
            "n_nan_p": int(nan.sum()), "n_nan_tau": int(sum(not np.isfinite(c["tau"]) for c in cells)), "n_reject": rej,
            "rate_incl_undefined": rej / n, "rate_excl_undefined": rej / valid if valid else float("nan"),
            "rate_diff_pp": 100 * ((rej / valid if valid else float("nan")) - rej / n),
            "n_reject_zero_tol_1e12": int((p12 < 0.05).sum()), "rejections_change_with_zero_tol": bool(int((p12 < 0.05).sum()) != rej)}


def census_parts(study: str, parts: list) -> list[dict]:
    """Census rows of every cell present in all participants of one study."""
    flat = [cells_of(p) for p in parts]
    keys = [k for k in flat[0] if all(k in f for f in flat)]
    return [census_cells(study, "|".join(str(x) for x in k), [f[k] for f in flat]) for k in keys]


def census_e1(gather, parts: dict, fam: str, tag: str, d: str, arm: str, k: int, guard_fn, reference: bool) -> dict | None:
    """Matched-refit convention: zero-variance decisions are undefined (status), counted in the denominator as non-rejection."""
    decs, missing = gather(parts, fam, tag, d, arm, k)
    if not decs:
        return None
    ds, n = list(decs.values()), len(decs)
    z0 = z12 = rej0 = 0
    for pid in decs:
        v = parts[pid][(fam, tag, d)][arm][:k]
        v = v[np.isfinite(v)]
        if v.size > 1:
            s = v.std(ddof=1)
            z0 += s == 0.0
            z12 += not s > 1e-12 * max(1.0, abs(float(v.mean())))
        rej0 += bool(stats.run_test(v, zero_tol=0.0)[0] < 0.05)
    und = sum(x["status"] != "ok" for x in ds)
    rej = sum(x["detect"] for x in ds)
    valid = [x for x in ds if x["status"] == "ok"]
    g = guard_fn(ds)
    gx = guard_fn(valid) if len(valid) > 1 else {"failed": None}
    return {"scope": "E1", "study": f"E1_{fam}", "cell": f"{tag}|{d}", "arm": arm, "k": k, "n_participants": n, "n_runs_total": n * k,
            "n_empty_arm_runs": int(sum(x["runs_dropped"] for x in ds)), "n_too_few_runs": int(sum(x["status"] == "too_few" for x in ds)),
            "n_zero_var_exact": int(z0), "n_zero_var_1e12": int(z12), "delta_zero_tol_count": int(z12 - z0), "n_nan_p": int(und),
            "n_nan_tau": int(sum(not np.isfinite(x["mean"]) for x in ds)), "n_reject": int(rej), "rate_incl_undefined": rej / n,
            "rate_excl_undefined": rej / (n - und) if n > und else float("nan"),
            "rate_diff_pp": 100 * ((rej / (n - und) if n > und else float("nan")) - rej / n), "n_reject_zero_tol_1e12": int(rej),
            "rejections_change_with_zero_tol": bool(rej0 != rej),
            "guard_changes_if_undefined_excluded": (bool(gx["failed"] != g["failed"]) if gx["failed"] is not None else None)
            if reference else None, "n_missing": int(missing)}


def census_summary(rows: list[dict]) -> dict:
    tot = lambda f, s: int(sum(r[f] for r in rows if r["scope"] == s))                                          # noqa: E731
    scopes = sorted({r["scope"] for r in rows})
    return {"label": "implementation census; nothing is imputed and no denominator is replaced", "cells": len(rows),
            "cells_by_scope": {s: sum(r["scope"] == s for r in rows) for s in scopes},
            "participant_cells_with_undefined_p": {s: tot("n_nan_p", s) for s in scopes},
            "cells_with_undefined_p": {s: sum(r["n_nan_p"] > 0 for r in rows if r["scope"] == s) for s in scopes},
            "zero_tol_count_differences": {s: tot("delta_zero_tol_count", s) for s in scopes},
            "empty_arm_runs": {s: tot("n_empty_arm_runs", s) for s in scopes},
            "cells_where_zero_tol_changes_rejections": sum(r["rejections_change_with_zero_tol"] for r in rows),
            "cells_where_excluding_undefined_changes_rate": sum(bool(r["rate_diff_pp"] and abs(r["rate_diff_pp"]) > 0) for r in rows),
            "max_abs_rate_difference_pp": max((abs(r["rate_diff_pp"]) for r in rows if np.isfinite(r["rate_diff_pp"])), default=0.0),
            "E1_reference_cells_where_guard_changes": [f"{r['study']}|{r['cell']}|{r['arm']}|k{r['k']}" for r in rows
                                                       if r.get("guard_changes_if_undefined_excluded")]}


# ==================================================================================================== RA-4
def changed_verdicts(old, new, path: str = "") -> tuple[int, list]:
    """Boolean leaves compared between two outputs of the same analysis; the changed ones."""
    n, ch = 0, []
    if isinstance(old, dict) and isinstance(new, dict):
        for k in old:
            if k in new:
                a, b = changed_verdicts(old[k], new[k], f"{path}/{k}")
                n, ch = n + a, ch + b
    elif isinstance(old, bool):
        n = 1
        if old != new:
            ch.append({"path": path, "base": old, "alternative": new})
    return n, ch


def estar_shifts(old, new, path: str = "") -> list[dict]:
    """Every E_star error node (mean, lo, hi) of two outputs side by side, with the shift in percentage points."""
    out = []
    if isinstance(old, dict) and isinstance(new, dict):
        if path.endswith("/E_star") and "error" in old and isinstance(old["error"], dict) and "mean" in old["error"]:
            a, b = old["error"], new["error"]
            return [{"node": path, "n": a.get("n"), "base_mean_pp": 100 * a["mean"], "alt_mean_pp": 100 * b["mean"],
                     "shift_pp": 100 * (b["mean"] - a["mean"]), "base_lo_pp": 100 * a["lo"], "base_hi_pp": 100 * a["hi"],
                     "alt_lo_pp": 100 * b["lo"], "alt_hi_pp": 100 * b["hi"], "sign_changes": bool(np.sign(a["mean"]) != np.sign(b["mean"])),
                     "material_ge_0.25pp": bool(abs(100 * (b["mean"] - a["mean"])) >= 0.25)}]
        for k in old:
            if k in new:
                out += estar_shifts(old[k], new[k], f"{path}/{k}")
    return out


# ==================================================================================================== RA-3
FLIP_STREAM_HS = 1921                 # historical HS-Stroke flip stream: default_rng([1921, participant, 1, round(100 q)])


def waveform_participant(u: dict, pid: int | None = None) -> dict:
    """Row-weighted (historical) and waveform-weighted cells of the waveform-flip refits of one participant."""
    y, dose, wave = u["y"].astype(np.int64), u["dose"], u["wave"].astype(np.int64)
    W, n = int(wave.max()) + 1, y.size
    m = np.bincount(wave, minlength=W).astype(np.float64)
    first = np.full(W, -1)
    first[wave[::-1]] = np.arange(n)[::-1]
    B = u["flip__waveform"].astype(bool)
    Bw, yw = B[:, first], y[first]
    ok = {"waves_contiguous": bool((m > 0).all()), "labels_constant_within_waveform": bool(np.array_equal(yw[wave], y)),
          "flips_constant_within_waveform": bool(np.array_equal(Bw[:, wave], B)),
          "copies_of_row_consistent": bool(np.array_equal(u["copies_of_row"].astype(np.int64), m[wave].astype(np.int64))),
          "HG_folds_keep_waveforms_together": bool(np.array_equal(u["HG__fold"][first][wave], u["HG__fold"])),
          "run0_unflipped": bool(not B[0].any() and dose[0] == 0)}
    if pid is not None:
        qs = [(float(q), int(np.isclose(dose, q).sum())) for q in sorted(set(np.round(dose[dose > 0], 6)))]
        gen = np.concatenate([np.zeros((1, W), dtype=bool)] + [np.random.default_rng([FLIP_STREAM_HS, int(pid), 1, int(round(q * 100))])
                                                               .random((k, W)) < q for q, k in qs])
        ok["flips_equal_regenerated_stream"] = bool(gen.shape == Bw.shape and np.array_equal(gen[:, wave], B))
    row, wv = {}, {}
    decs = sorted({k.split("__")[2] for k in u if k.startswith("HR__waveform__") and k.endswith("__pred")})
    for tag in ("HR", "HG"):
        for d in decs:
            pred = u[f"{tag}__waveform__{d}__pred"]
            row[tag, d] = es.unit_cell(pred, y, np.arange(n), B, dose, es.Q)
            wv[tag, d] = scoring.cell(scoring.unit_scores(pred, yw, wave), Bw, dose, es.Q, 1.0)
    return {"row": row, "wave": wv, "W": W, "n": n, "decoders": decs,
            "D_eff": W * float((m ** 2).sum()) / float(m.sum()) ** 2, "checks": ok}


CLIPS = ("n_conf_wave", "W", "n_conf_rows")


def waveform_estar(c: dict, clip: str, c_row: dict, W: int) -> float:
    """E* of a waveform-weighted cell under one declared clip count for A0 (and for the arms with n_conf_rows)."""
    nc, nf = (c_row["n_cong"], c_row["n_conf"]) if clip == "n_conf_rows" else (c["n_cong"], c["n_conf"])
    beta = 0.5 * (scoring.lg(c["a_cong"], nc) - scoring.lg(c["a_conf"], nf))
    return float(expit(scoring.lg(c["a0"], W if clip == "W" else nf) - beta))


def weighting_cells(pw: list[dict], weight: str, clip: str | None) -> dict:
    out = {}
    for d in pw[0]["decoders"]:
        cs, rf = [p[weight]["HR", d] for p in pw], [p[weight]["HG", d] for p in pw]
        e = None if clip is None else [waveform_estar(c, clip, p["row"]["HR", d], p["W"]) for c, p in zip(cs, pw)]
        c = es.leaky_cell(cs, rf, e_star=e)
        c["tau_ci"] = stats.mean_ci([x["tau"] for x in cs])
        c["tau_inside_1pp"] = stats.inside(c["tau_ci"], 0.010)
        c["tau_reference_inside_1pp"] = stats.inside(c["tau_reference_pipeline"], 0.010)
        out[d] = c
    for d, p in stats.holm({d: out[d]["tau"]["p_greater"] for d in out}).items():
        out[d]["tau"].update({"holm_p": p, "supported": bool(p < 0.05)})
    return out


def null_cell(cells: list[dict]) -> dict:
    out = {}
    for est, pt, pr in (("pooled_R", "tau", "p_run"), ("RR", "RR", "p_run"), ("HTc", "HTc", "p_run_htc"), ("HT", "HT", "p_run_ht")):
        p = np.array([c[pr] for c in cells])
        out[est] = {**stats.one_sided([c[pt] for c in cells], with_less=True), "run_level_reject": int((p < 0.05).sum()),
                    "run_level_undefined": int((~np.isfinite(p)).sum())}
    return out


BOOLEANS = (("tau_supported", lambda c: c["tau"]["supported"]), ("tau_inside_1pp", lambda c: c["tau_inside_1pp"]),
            ("tau_reference_inside_1pp", lambda c: c["tau_reference_inside_1pp"]), ("interval_supported", lambda c: c["interval"]["supported"]),
            ("interval_contradicted", lambda c: c["interval"]["contradicted"]), ("E_star_rule_ii", lambda c: c["E_star"]["rule_ii"]),
            ("MIX_rule_ii", lambda c: c["MIX"]["rule_ii"]), ("identity_dominated_cell", lambda c: c["identity_dominated_cell"]))
QUANT = (("reference", lambda c: c["reference"]), ("leaky_a0", lambda c: c["leaky_a0"]), ("inflation", lambda c: c["inflation"]),
         ("tau", lambda c: c["tau"]), ("tau_reference_pipeline", lambda c: c["tau_reference_pipeline"]),
         ("E_star_error", lambda c: c["E_star"]["error"]), ("MIX_error", lambda c: c["MIX"]["error"]), ("L0_error", lambda c: c["L0"]["error"]),
         ("U0_error", lambda c: c["U0"]["error"]), ("ref_minus_L0", lambda c: c["interval"]["ref_minus_L0"]),
         ("U0_minus_ref", lambda c: c["interval"]["U0_minus_ref"]))


def copies_weighting(pw: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """RA-3 tables: quantities per weighting, paired shifts with the materiality criteria, and a summary."""
    n = len(pw)
    decs = pw[0]["decoders"]
    variants = {"equal_row_historical": weighting_cells(pw, "row", None),
                **{f"equal_waveform[{c}]": weighting_cells(pw, "wave", c) for c in CLIPS}}
    rows, mat = [], []
    for d in decs:
        for vn, v in variants.items():
            c = v[d]
            for q, f in QUANT:
                r = f(c)
                rows.append({"cell": f"HR|waveform|{d}", "weighting": vn, "quantity": q, "n": r["n"], "mean": r["mean"], "lo": r["lo"],
                             "hi": r["hi"], "p_greater": r.get("p_greater"), "p_less": r.get("p_less"), "holm_p": r.get("holm_p")})
            for q, f in BOOLEANS:
                rows.append({"cell": f"HR|waveform|{d}", "weighting": vn, "quantity": f"decision:{q}", "n": n, "value": bool(f(c))})
            for q in ("run_level_detection_rate", "run_level_rejection_rate_reference"):
                rows.append({"cell": f"HR|waveform|{d}", "weighting": vn, "quantity": q, "n": n, "mean": c[q]})
        for tag in ("HR", "HG"):
            for w in ("row", "wave"):
                for est, r in null_cell([p[w][tag, d] for p in pw]).items():
                    rows.append({"cell": f"{tag}|waveform|{d}", "weighting": "equal_row_historical" if w == "row" else "equal_waveform",
                                 "quantity": f"own-label contrast {est}", "n": r["n"], "mean": r["mean"], "lo": r["lo"], "hi": r["hi"],
                                 "p_greater": r["p_greater"], "p_less": r["p_less"], "run_level_reject": r["run_level_reject"],
                                 "run_level_undefined": r["run_level_undefined"]})
    base = variants["equal_row_historical"]
    for d in decs:
        def vec(w, tag, f, d=d):
            return np.array([p[w][tag, d][f] for p in pw])
        rr, rw = vec("row", "HG", "a0"), vec("wave", "HG", "a0")
        shifts = {"A0 (HR)": vec("wave", "HR", "a0") - vec("row", "HR", "a0"), "reference (HG A0)": rw - rr}
        for tag in ("HR", "HG"):
            for f in ("tau", "RR", "HTc", "HT"):
                shifts[f"own-label contrast {f} ({tag})"] = vec("wave", tag, f) - vec("row", tag, f)
        rec = {w: [es._network_est({**p[w]["HR", d], "se_tau": p[w]["HR", d].get("se_tau", float("nan"))}) for p in pw] for w in ("row", "wave")}
        for f in ("MIX", "L0", "U0"):
            shifts[f"{f} value"] = np.array([b[f] - a[f] for a, b in zip(rec["row"], rec["wave"])])
            shifts[f"{f} error"] = shifts[f"{f} value"] - (rw - rr)
        for c in CLIPS:
            e = np.array([waveform_estar(p["wave"]["HR", d], c, p["row"]["HR", d], p["W"]) for p in pw])
            shifts[f"E* error [{c}]"] = (e - rw) - (np.array([x["E_star"] for x in rec["row"]]) - rr)
        big = False
        for q, x in shifts.items():
            ci = stats.mean_ci(x)
            m = bool(abs(ci["mean"]) >= 0.005)
            big |= m
            mat.append({"cell": f"HR|waveform|{d}", "quantity": q, "n": ci["n"], "shift_pp": 100 * ci["mean"], "lo_pp": 100 * ci["lo"],
                        "hi_pp": 100 * ci["hi"], "max_abs_participant_shift_pp": float(100 * np.nanmax(np.abs(x))),
                        "criterion": "abs mean shift >= 0.50 pp", "met": m})
        flips, rates = [], []
        for vn in list(variants)[1:]:
            for q, f in BOOLEANS:
                if bool(f(variants[vn][d])) != bool(f(base[d])):
                    flips.append(f"{q} ({vn})")
            for q in ("run_level_detection_rate", "run_level_rejection_rate_reference"):
                if abs(variants[vn][d][q] - base[d][q]) >= 1 / n - 1e-12:
                    rates.append(f"{q} ({vn}): {base[d][q]:.4f} -> {variants[vn][d][q]:.4f}")
        ex0 = lambda w: not (lambda c: c["lo"] <= 0 <= c["hi"])(stats.mean_ci([p[w]["HG", d]["tau"] for p in pw]))     # noqa: E731
        if ex0("row") != ex0("wave"):
            flips.append("HG reference interval excludes 0")
        mat.append({"cell": f"HR|waveform|{d}", "quantity": "decision flips", "n": n, "criterion": "any boolean cohort decision flips",
                    "met": bool(flips), "detail": "; ".join(flips) or "none"})
        mat.append({"cell": f"HR|waveform|{d}", "quantity": "run-level rate changes", "n": n, "criterion": f"change >= 1/{n}",
                    "met": bool(rates), "detail": "; ".join(rates) or "none"})
        mat.append({"cell": f"HR|waveform|{d}", "quantity": "MATERIAL (any criterion)", "n": n, "criterion": "any of the above",
                    "met": bool(flips or rates or big)})
    D = np.array([p["D_eff"] for p in pw])
    summ = lambda v: {"mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())} if v.size else {  # noqa: E731
        "mean": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    clip_active = lambda val, cnt: bool(cnt > 0 and (val < 0.5 / cnt or val > 1.0 - 0.5 / cnt))          # noqa: E731
    vr = {}
    for tag in ("HG", "HR"):
        for d in decs:
            for f in ("rr_runs", "htc_runs", "ht_runs"):
                a = np.array([p["row"][tag, d][f].var(ddof=1) for p in pw])
                b = np.array([p["wave"][tag, d][f].var(ddof=1) for p in pw])
                ok = b > 1e-12
                q = a[ok] / b[ok]
                bm = float(b.mean())
                vr[f"{tag}|waveform|{d}|{f}"] = {
                    "participants_used": int(ok.sum()), "n_zero_denominator": int((~ok).sum()), **summ(q),
                    "ratio_of_mean_variances": float(a.mean() / bm) if bm > 0.0 else float("nan"),
                }
    act = {f"{d}|{c}": int(sum(clip_active(p["wave"]["HR", d]["a0"], {"n_conf_wave": p["wave"]["HR", d]["n_conf"], "W": p["W"],
                                                                      "n_conf_rows": p["row"]["HR", d]["n_conf"]}[c]) for p in pw))
           for d in decs for c in CLIPS}
    act_hist = {d: int(sum(clip_active(p["row"]["HR", d]["a0"], p["row"]["HR", d]["n_conf"]) for p in pw)) for d in decs}
    checks = {}
    for p in pw:
        for k, v in p["checks"].items():
            checks[k] = checks.get(k, 0) + bool(v)
    summary = {"label": "post-outcome evaluation-weighting sensitivity; classifiers were trained on rows including copies and were not retrained",
               "participants": n, "kish_design_effect_D_eff": summ(D), "effective_waveforms_N_eff": summ(np.array([p["W"] / p["D_eff"] for p in pw])),
               "waveforms_W": summ(np.array([float(p["W"]) for p in pw])), "rows_n": summ(np.array([float(p["n"]) for p in pw])),
               "kish_conditions": "D_eff equals the variance ratio only for independent waveform contributions with equal means and equal "
                                  "variances; it is a descriptive weight summary here, not a variance estimate",
               "empirical_run_to_run_variance_ratio_row_over_waveform": vr, "A0_clip_active_participants": act,
               "A0_clip_active_historical_rows": act_hist,
               "waveform_grouping_checks": checks, "material": {r["cell"]: r["met"] for r in mat if r["quantity"].startswith("MATERIAL")}}
    return rows, mat, summary


# ==================================================================================================== RA-6
def parity_strata(rec: dict, strata: dict) -> list[dict]:
    """rec[(route, network, arm)] = list of {mg, same, size, diff} per participant (arm LD or IRL); strata: label -> predicate on mg."""
    rows = []
    routes = sorted({k[0] for k in rec}, key=("G500", "W500", "G2000", "N2000").index)
    nets = sorted({k[1] for k in rec})
    for lab, sel in strata.items():
        for tag in routes:
            for n in nets:
                for arm in ("LD", "IRL", "LD+IRL"):
                    if arm == "LD+IRL":                 # one agreement share per participant over its four refits
                        L, I = rec[tag, n, "LD"], rec[tag, n, "IRL"]
                        items = [{"mg": a["mg"], "same": a["same"] + b["same"], "size": a["size"] + b["size"], "diff": []} for a, b in zip(L, I)]
                    else:
                        items = rec[tag, n, arm]
                    items = [x for x in items if sel(x["mg"])]
                    if not items:
                        continue
                    sh = np.array([x["same"] / x["size"] for x in items])
                    same, size = sum(x["same"] for x in items), sum(x["size"] for x in items)
                    row = {"stratum": lab, "route": tag, "network": n, "arm": arm, "participants": len(items),
                           "refits": len(items) * (4 if arm == "LD+IRL" else 2), "predictions_identical": same, "predictions_total": size,
                           "agreement_pooled": same / size, "agreement_participant_mean": float(sh.mean()),
                           "agreement_participant_median": float(np.median(sh)), "agreement_participant_min": float(sh.min()),
                           "participants_fully_identical": int((sh == 1).sum())}
                    if arm != "LD+IRL":
                        row.update({f"stat_diff_{k}": v for k, v in dq([v for x in items for v in x["diff"]]).items()})
                    rows.append(row)
    return rows


# ==================================================================================================== RA-7
def inventory(inv: list[dict], root: str | Path, tol: float = 1e-9) -> tuple[list[dict], dict]:
    """inv: rows of PLOTTED_figS_estar_inventory.tsv (element = source/path to the E_star node); root: archive root."""
    root, cache, worst, ok = Path(root), {}, 0.0, 0
    for r in inv:
        f = r["source"]
        node = cache.setdefault(f, json.loads((root / f).read_text(encoding="utf-8")))
        for k in r["element"][len(f) + 1:].split("/"):
            node = node[k]
        e = node["error"]
        d = max(abs(100 * e["mean"] - float(r["x_point"])), abs(100 * e["lo"] - float(r["x_lo"])), abs(100 * e["hi"] - float(r["x_hi"])))
        worst = max(worst, d)
        ok += d <= tol
    nested = [r for r in inv if "r18_confirmatory_40" in r["element"]]
    dist = [r for r in inv if "r18_confirmatory_40" not in r["element"]]
    parent = {r["element"].replace("/all/", "/r18_confirmatory_40/") for r in dist if "/all/" in r["element"]}
    v = lambda rs: np.array([float(r["x_point"]) for r in rs])                                                       # noqa: E731
    hi, lo = np.array([float(r["x_hi"]) for r in inv]), np.array([float(r["x_lo"]) for r in inv])
    rows = []
    for coh, pat in (("Dreyer2023", "dreyer2023"), ("Lee2019", "lee2019"), ("DEAP", "deap"), ("HS-Stroke", "hsstroke")):
        a, b = [r for r in dist if pat in r["source"]], [r for r in nested if pat in r["source"]]
        rows.append({"cohort": coh, "distinct_cells": len(a), "distinct_negative": int((v(a) < 0).sum()), "nested_rows": len(b),
                     "nested_negative": int((v(b) < 0).sum()) if b else 0, "min_pp": float(v(a).min()), "max_pp": float(v(a).max())})
    summary = {"label": "description correction; cells share participants across decoders, routes and flip units and are not independent evidence units",
               "checks": {"rows_equal_to_source": ok, "rows": len(inv), "max_abs_difference_pp": worst,
                          "nested_rows_have_parent": all(r["element"] in parent for r in nested),
                          "no_duplicate_row": len({r["element"] for r in inv}) == len(inv)},
               "counts": {"rows": len(inv), "negative_of_all": int((v(inv) < 0).sum()), "distinct": len(dist),
                          "negative_of_distinct": int((v(dist) < 0).sum()), "nested": len(nested), "negative_of_nested": int((v(nested) < 0).sum())},
               "range_pp_unrounded": [float(v(inv).min()), float(v(inv).max())],
               "range_distinct_pp_unrounded": [float(v(dist).min()), float(v(dist).max())],
               "positive_rows": [{"row": r["row_label"], "mean_pp": float(r["x_point"]), "lo_pp": float(r["x_lo"]), "hi_pp": float(r["x_hi"])}
                                 for r in inv if float(r["x_point"]) > 0],
               "rows_with_interval_entirely_below_0": int((hi < 0).sum()), "rows_with_interval_entirely_above_0": int((lo > 0).sum()),
               "identity_dominated_rows": int(sum("identity-dominated" in r["quantity"] for r in inv))}
    return rows, summary


# ======================================================================================== E2: decision flags
def decisions(kind: str, res: dict) -> dict:
    """Decision extractor of one recovery output (recovery --kind KIND): key -> (decision kind, value)."""
    if kind == "classical":
        return es.classical_decisions(res)
    if kind == "network":
        return es.network_decisions(res["all"], res["per_epoch"])
    if kind == "segment":
        return es.c_decisions(res)
    if kind == "copies":
        return es.d_decisions(res)
    if kind == "lowdose":
        return es.f_decisions(res.get("F1_low_dose"), res.get("F3_exact_count_flips"))
    raise ValueError(f"unknown kind {kind!r}")


def decision_flags(studies: dict) -> tuple[list[dict], dict]:
    """studies: label -> (kind, base output, alternative output or None). Rows: every decision; counts per study and kind."""
    rows, counts = [], {}
    for lab, (kind, base, alt) in studies.items():
        db = decisions(kind, base)
        da = decisions(kind, alt) if alt is not None else None
        c = counts.setdefault(lab, {})
        for k, (kd, v) in db.items():
            r = {"study": lab, "decision": k, "kind": kd, "base": v}
            c[f"{kd}_decisions"] = c.get(f"{kd}_decisions", 0) + 1
            if da is not None:
                w = da.get(k, (kd, None))[1]
                ch = bool(isinstance(v, bool) and isinstance(w, bool) and v != w)
                r.update({"alternative": w, "changed": ch,
                          "direction": ("met -> not met" if v else "not met -> met") if ch else ""})
                c[f"{kd}_changed"] = c.get(f"{kd}_changed", 0) + ch
            rows.append(r)
    tot = {}
    for c in counts.values():
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v
    ch = [r for r in rows if r.get("changed") and r["kind"] == "recovery"]
    return rows, {"per_study": counts, "totals": tot, "recovery_changed": len(ch),
                  "recovery_changed_by_direction": {d: sum(r["direction"] == d for r in ch) for d in ("met -> not met", "not met -> met")},
                  "note": "decisions are sub-criteria of shared cells, not independent models or findings"}


def decision_flags_from_e2(e2: dict) -> tuple[list[dict], dict]:
    """Recount the recovery decisions and their ARMS_C changes from an archived E2 sensitivity aggregate."""
    rows, per = [], {}
    for lab, s in e2["studies"].items():
        n = ch = 0
        for k, v in s["decisions"].items():
            if v.get("kind") != "recovery":
                continue
            n += 1
            ch += bool(v["changed"])
            rows.append({"study": lab, "decision": k, "kind": "recovery", "base": v["R"], "alternative": v["ARMS_C"], "changed": bool(v["changed"]),
                         "direction": ("met -> not met" if v["R"] else "not met -> met") if v["changed"] else ""})
        per[lab] = {"recovery_decisions": n, "recovery_changed": ch, "stored_counts": {k: s["counts"].get(k) for k in ("recovery_verdicts", "recovery_changed_ARMS_C")}}
    c = [r for r in rows if r["changed"]]
    return rows, {"per_study": per, "recovery_decisions": len(rows), "recovery_changed": len(c),
                  "recovery_changed_by_direction": {d: sum(r["direction"] == d for r in c) for d in ("met -> not met", "not met -> met")},
                  "equal_to_stored_counts": all(v["recovery_decisions"] == v["stored_counts"]["recovery_verdicts"] and
                                                v["recovery_changed"] == v["stored_counts"]["recovery_changed_ARMS_C"] for v in per.values())}
