"""Recovery analyses of the own-label refits: per-participant cells and the cohort decision rules.

Each aggregator re-codes the documented decision rules of one analysis from per-participant cells produced by
scoring.cell:
  classical_*   confirmatory classical cohorts (Lee2019, Dreyer2023): tests C0-C5, recovery of E*, MIX, MID;
  network_*     EEGNet-8,2 and ShallowConvNet refits (final epoch, per-epoch readouts, best-test-epoch path S and its
                leave-own-trial-out counterpart S0);
  module_c      segment-level emotion-recognition protocol (DEAP band power and networks);
  module_d      natural exact copies (HS-Stroke), flipped by row and by waveform;
  module_f1/f3  low-dose and exact-count flips.
Variants change only what each cell feeds into the rules:
  'R'      pooled ratio (the reported analyses);
  'HTc'    tau := HTc and the run-level p := run-level test over per-run HTc values (tau decisions only);
  'HT'     tau := HT, run-level p over per-run HT values (tau decisions only);
  'ARMS_C' a_cong, a_conf := centred-HT arm means and tau := their difference (recovery verdicts only).
Inputs are unit files in the layout documented in docs/UNIT_LAYOUT.md.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as st
from scipy.special import expit

from . import scoring, units
from .stats import holm, inside, mean_ci, one_sided

VARIANTS = ("R", "HTc", "HT", "ARMS_C")
A0_CLIP = "n_conf"        # clip count of A0 in E*: n_conf (historical) or n0 (sensitivity RA-4); set by recovery --a0-clip


def a0_rows(c: dict) -> float:
    """Rows used to clip A0 in E*: the flipped arm pooled over the q refits (n_conf, historical) or the scored rows of the
    unmodified refit (n0 = (n_cong + n_conf) / refits x rows per unit)."""
    if A0_CLIP == "n_conf":
        return c["n_conf"] * c["w"]
    if A0_CLIP == "n0":
        return (c["n_cong"] + c["n_conf"]) / c["n_runs"] * c["w"]
    raise ValueError(f"A0_CLIP must be n_conf or n0, not {A0_CLIP!r}")


def variant(c: dict, v: str) -> dict:
    if v == "R":
        return c
    c = dict(c)
    if v == "HTc":
        c["tau"], c["p_run"] = c["HTc"], c["p_run_htc"]
    elif v == "HT":
        c["tau"], c["p_run"] = c["HT"], c["p_run_ht"]
    elif v == "ARMS_C":
        c["a_cong"], c["a_conf"] = c["mu0_c"], c["mu1_c"]
        c["tau"] = c["mu0_c"] - c["mu1_c"]
    return c


# ------------------------------------------------------------------------------------------------- loading
def iter_units(dirs: list, check: str = "design"):
    """Yield (participant, merged arrays) over the union of participants, merging unit directories per participant.

    check='design': y, flip, dose must agree between directories; check='all': every shared key must agree.
    Directories must exist and hold unit files (FileNotFoundError otherwise).
    Under check='design' a prediction or score key present in two directories with different values is an error
    (the merge would otherwise keep only the last directory's copy)."""
    files: dict[int, list] = {}
    for f in units.unit_files(dirs):
        files.setdefault(units.participant_of(f), []).append(f)
    for pid in sorted(files):
        m: dict = {}
        for f in files[pid]:
            with np.load(f, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            keys = [k for k in d if k in m] if check == "all" else [
                k for k in d if k in m and (k in ("y", "flip", "dose") or k.endswith(("__pred", "__score", "__predep")))]
            for k in keys:
                if k in m and k in d and not (m[k].shape == d[k].shape and np.array_equal(m[k], d[k])):
                    raise RuntimeError(f"{f.parent.name}: key {k} disagrees between directories")
            m.update(d)
        yield pid, m


def unit_cell(pred, y, unit_of_row, flip, dose, q) -> dict:
    S = scoring.unit_scores(pred, y, unit_of_row)
    return scoring.cell(S, flip, dose, q, unit_of_row.size / y.size)


# ================================================================================= classical cohorts (confirmatory)
Q, QS = 0.05, 0.5
PILOT = ("MDM", "CSPLDA", "TSLR", "TSSVM", "TS1NN")
SIX = PILOT + ("TSMLP",)
C3_CELLS = (("W500", "TSLR"), ("W500", "TSSVM"), ("W1000", "TSLR"), ("W1000", "TSSVM"), ("W500", "TSMLP"))
WEAK_CELLS = (("W500", "MDM"), ("W500", "CSPLDA"), ("W1000", "MDM"), ("W1000", "CSPLDA"), ("N2000", "MDM"),
              ("N2000", "CSPLDA"), ("N2000", "TSLR"), ("N2000", "TSSVM"), ("N2000", "TS1NN"), ("Sout", "TSLR"))
REF = {"W500": "G500", "W1000": "G1000", "N2000": "G2000", "Sout": "Sin"}


def classical_participant(u: dict) -> dict:
    y, dose, flip = u["y"].astype(np.int64), u["dose"], u["flip"].astype(bool)
    doses = sorted(float(q) for q in np.unique(dose) if q > 0)
    out = {}
    for key in [k for k in u if k.endswith("__pred")]:
        tag, d = key.split("__")[:2]
        trial = u[f"{tag}__trial"].astype(np.int64)
        S = scoring.unit_scores(u[key], y, trial)
        sc = u[f"{tag}__{d}__score"]
        continuous = np.unique(sc[0]).size > 2
        for q in doses:
            c = scoring.cell(S, flip, dose, q, trial.size / y.size)
            runs = np.flatnonzero(np.isclose(dose, q))
            c["score_mid"] = scoring.score_midpoint(sc, y, trial, flip, runs) if continuous else float("nan")
            out[tag, d, q] = c
    return out


def _lgw(c, which):
    return scoring.lg(c[f"a_{which}"], c[f"n_{which}"] * c["w"])


def _beta(c):
    return 0.5 * (_lgw(c, "cong") - _lgw(c, "conf"))


def _estar_classical(c):
    return float(expit(scoring.lg(c["a0"], a0_rows(c)) - _beta(c)))


def _dominated(c):
    return c["tau"] > 0.60 or c["a_cong"] > 0.98 or c["a_conf"] < 0.02


def _pair_agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    i, j = np.triu_indices(a.size, 1)
    return float(np.mean(np.sign(a[i] - a[j]) == np.sign(b[i] - b[j])))


def classical_tests(units: list[dict], v: str) -> dict:
    units = [{k: variant(c, v) for k, c in u.items()} for u in units]
    n = len(units)
    have = lambda tag, d, q=Q: all((tag, d, q) in u for u in units)                      # noqa: E731
    col = lambda tag, d, f, q=Q: np.array([u[tag, d, q][f] for u in units])            # noqa: E731
    res = {"n_participants": n}
    tau0 = np.mean([col("G500", d, "tau") for d in PILOT], axis=0)
    ci = mean_ci(tau0)
    free = [k for k in units[0] if k[0] in REF.values() and all(k in u for u in units)]
    excl = sum(1 for k in free if (lambda m: m["lo"] > 0 or m["hi"] < 0)(mean_ci([u[k]["tau"] for u in units])))
    p_all = np.array([u[k]["p_run"] for k in free for u in units])
    res["C0"] = {"primary_tau_mean_over_pilot_decoders_G500": ci, "margin": 0.010, "supported": inside(ci, 0.010),
                 "leak_free_cells": len(free), "cells_with_interval_excluding_0": excl,
                 "run_level_tests": int(np.isfinite(p_all).sum()),
                 "run_level_rejection_rate_upper_05": float(np.nanmean(p_all < 0.05)),
                 "run_level_rejection_rate_lower_05": float(np.nanmean(p_all > 0.95))}
    decs = [d for d in SIX if have("W500", d)]
    c1 = {d: one_sided(col("W500", d, "tau")) for d in decs}
    hp = holm({d: c1[d]["p_greater"] for d in decs})
    for d in decs:
        c1[d].update({"holm_p": hp[d], "supported": bool(hp[d] < 0.05),
                      "run_level_detection_rate": float(np.mean(col("W500", d, "p_run") < 0.05))})
    res["C1"] = {"W500": c1, "secondary": {
        f"{t}|{d}": {**one_sided(col(t, d, "tau")), "run_level_detection_rate": float(np.mean(col(t, d, "p_run") < 0.05))}
        for t in ("W1000", "N2000", "Sout") for d in PILOT if have(t, d)}}
    c2 = {}
    for d in decs:
        ref, leak, conf = col("G500", d, "a0"), col("W500", d, "a0"), col("W500", d, "a_conf")
        ok = (conf <= ref) & (ref <= leak)
        applies = d in ("TSLR", "TSSVM", "TSMLP", "TS1NN")
        c2[d] = {"bracket_holds": int(ok.sum()), "share": float(ok.mean()), "lower_side_violations": int((conf > ref).sum()),
                 "upper_side_violations": int((ref > leak).sum()), "rule_applies": applies,
                 "supported": bool(ok.mean() >= 0.90) if applies else None}
    res["C2"] = c2

    def cell_stats(tag, d):
        ref, leak = col(REF[tag], d, "a0"), col(tag, d, "a0")
        est = np.array([_estar_classical(u[tag, d, Q]) for u in units])
        scr = np.array([_estar_classical(u[tag, d, QS]) for u in units]) if have(tag, d, QS) else None
        sm = col(tag, d, "score_mid")
        e_leak, e_est = leak - ref, est - ref
        out = {"n_identity_dominated": int(sum(_dominated(u[tag, d, Q]) for u in units)),
               "leaky": {"error": mean_ci(e_leak), "mae": float(np.abs(e_leak).mean())},
               "E_star": {"error": mean_ci(e_est), "mae": float(np.abs(e_est).mean()), "rmse": float(np.sqrt((e_est ** 2).mean())),
                          "r_with_reference": float(np.corrcoef(est, ref)[0, 1]), "n_negative_error": int((e_est < 0).sum())},
               "reference": mean_ci(ref), "tau": mean_ci(col(tag, d, "tau")), "beta_logit": mean_ci([_beta(u[tag, d, Q]) for u in units]),
               "D": one_sided(np.abs(e_leak) - np.abs(e_est))}
        out["excluded_as_identity_dominated"] = bool(out["n_identity_dominated"] > n / 2)
        if scr is not None:
            out["scramble_only"] = {"error": mean_ci(scr - ref), "mae": float(np.abs(scr - ref).mean())}
            out["scramble_minus_E_star_error"] = mean_ci(scr - est)
        if np.isfinite(sm).all():
            out["score_midpoint"] = {"error": mean_ci(sm - ref), "mae": float(np.abs(sm - ref).mean())}
        for name in ("probit_version", "mixture", "lower_bound"):
            vals = []
            for u in units:
                c = u[tag, d, Q]
                if name == "probit_version":
                    vals.append(scoring.probit_mid_nc(c["a_cong"], c["a_conf"], c["a0"], c["n_cong"] * c["w"], c["n_conf"] * c["w"]))
                elif name == "mixture":
                    vals.append(c["a_conf"] / (1.0 - c["tau"]) if c["tau"] < 1.0 else float("nan"))
                else:
                    vals.append(c["a_conf"])
            vals = np.array(vals)
            out[name] = {"error": mean_ci(vals - ref), "mae": float(np.abs(vals - ref).mean())}
        return out

    c3, tested = {}, {}
    for tag, d in C3_CELLS:
        if have(tag, d):
            s = cell_stats(tag, d)
            c3[f"{tag}|{d}"] = s
            if not s["excluded_as_identity_dominated"]:
                tested[f"{tag}|{d}"] = s["D"]["p_greater"]
    hp = holm(tested)
    for k, s in c3.items():
        if k in hp:
            rule_i = hp[k] < 0.05
            rule_ii = s["E_star"]["mae"] <= 0.5 * s["leaky"]["mae"] and abs(s["E_star"]["error"]["mean"]) <= 0.030
            s.update({"holm_p": hp[k], "rule_i_error_reduced": bool(rule_i), "rule_ii_accuracy": bool(rule_ii),
                      "recovered": bool(rule_i and rule_ii), "prediction_negative_error_holds": bool(s["E_star"]["error"]["mean"] < 0)})
    weak = {}
    for tag, d in WEAK_CELLS:
        if have(tag, d):
            s = cell_stats(tag, d)
            s["expectation_not_worse_by_1pp"] = bool(s["E_star"]["mae"] - s["leaky"]["mae"] <= 0.010)
            weak[f"{tag}|{d}"] = s
    extra = {f"{tag}|{d}": cell_stats(tag, d) for tag, d in (("W500", "TS1NN"), ("W1000", "TS1NN")) if have(tag, d)}
    res["C3"] = {"cells": c3, "weak_leak_cells": weak, "identity_dominated_reference_cells": extra}

    def ordering(dlist):
        ref = np.stack([col("G500", d, "a0") for d in dlist])
        leak = np.stack([col("W500", d, "a0") for d in dlist])
        est = np.stack([[_estar_classical(u["W500", d, Q]) for u in units] for d in dlist])
        pa_e = np.array([_pair_agreement(est[:, i], ref[:, i]) for i in range(n)])
        pa_l = np.array([_pair_agreement(leak[:, i], ref[:, i]) for i in range(n)])
        kt = lambda x, y: float(st.kendalltau(x, y).statistic)                             # noqa: E731
        return {"decoders": list(dlist), "reference_cohort_mean": ref.mean(1).tolist(), "leaky_cohort_mean": leak.mean(1).tolist(),
                "E_star_cohort_mean": est.mean(1).tolist(), "pair_agreement_E_star": mean_ci(pa_e),
                "pair_agreement_leaky": mean_ci(pa_l), "difference": one_sided(pa_e - pa_l),
                "kendall_cohort_E_star": kt(est.mean(1), ref.mean(1)), "kendall_cohort_leaky": kt(leak.mean(1), ref.mean(1))}

    c4 = ordering(decs)
    c4["supported"] = bool(c4["difference"]["p_greater"] < 0.05)
    nondom = [d for d in decs if sum(_dominated(u["W500", d, Q]) for u in units) <= n / 2]
    res["C4"] = {"all_decoders": c4, "non_dominated_decoders": ordering(nondom) if len(nondom) >= 3 else None}
    c5 = {"a_delta_beta_scramble_minus_primary": {}, "b_harm_minus_help_logit": {}, "c_scramble_only_vs_E_star": {}}
    for tag in ("W500", "W1000", "Sout"):
        for d in SIX:
            if have(tag, d) and have(tag, d, QS):
                c5["a_delta_beta_scramble_minus_primary"][f"{tag}|{d}"] = one_sided(
                    [_beta(u[tag, d, QS]) - _beta(u[tag, d, Q]) for u in units])
    a_svm = c5["a_delta_beta_scramble_minus_primary"].get("W500|TSSVM")
    a_lr = c5["a_delta_beta_scramble_minus_primary"].get("W500|TSLR")
    c5["a_supported_TSSVM"] = bool(a_svm["p_greater"] < 0.05) if a_svm else None
    c5["a_expectation_TSLR_within_0.10"] = bool(abs(a_lr["mean"]) <= 0.10) if a_lr else None
    pb = {}
    for d in ("TSLR", "TSSVM"):
        if have("W500", d):
            x = []
            for u in units:
                c, r = u["W500", d, Q], u["G500", d, Q]
                nn = c["n_conf"] * c["w"]
                zr = scoring.lg(r["a_all"], nn)
                x.append((zr - scoring.lg(c["a_conf"], nn)) - (scoring.lg(c["a_cong"], c["n_cong"] * c["w"]) - zr))
            c5["b_harm_minus_help_logit"][d] = one_sided(x)
            pb[d] = c5["b_harm_minus_help_logit"][d]["p_greater"]
    for d, p in holm(pb).items():
        c5["b_harm_minus_help_logit"][d].update({"holm_p": p, "supported": bool(p < 0.05)})
    for d in ("TSLR", "TSSVM"):
        if have("W500", d) and have("W500", d, QS):
            diff = np.array([_estar_classical(u["W500", d, QS]) - _estar_classical(u["W500", d, Q]) for u in units])
            r = one_sided(-diff)
            c5["c_scramble_only_vs_E_star"][d] = {"scramble_minus_E_star": mean_ci(diff), "p_scramble_more_negative": r["p_greater"]}
    cs = c5["c_scramble_only_vs_E_star"]
    c5["c_supported_TSSVM"] = bool(cs["TSSVM"]["p_scramble_more_negative"] < 0.05) if "TSSVM" in cs else None
    c5["c_expectation_TSLR_within_1pp"] = bool(abs(cs["TSLR"]["scramble_minus_E_star"]["mean"]) <= 0.010) if "TSLR" in cs else None
    res["C5"] = c5
    return res


def classical_decisions(res: dict) -> dict:
    """{id: (kind, value)}: kind 'tau', 'rate' or 'recovery'."""
    out = {"C0.supported": ("tau", res["C0"]["supported"]),
           "C0.rejection_upper": ("rate", res["C0"]["run_level_rejection_rate_upper_05"]),
           "C0.rejection_lower": ("rate", res["C0"]["run_level_rejection_rate_lower_05"])}
    for d, c in res["C1"]["W500"].items():
        out[f"C1.W500|{d}.supported"] = ("tau", c["supported"])
        out[f"C1.W500|{d}.detection_rate"] = ("rate", c["run_level_detection_rate"])
    for k, c in res["C1"]["secondary"].items():
        out[f"C1.{k}.p<0.05"] = ("tau", bool(c["p_greater"] < 0.05))
        out[f"C1.{k}.sign"] = ("tau", bool(c["mean"] > 0))
        out[f"C1.{k}.detection_rate"] = ("rate", c["run_level_detection_rate"])
    for d, c in res["C2"].items():
        if c["rule_applies"]:
            out[f"C2.{d}.supported"] = ("recovery", c["supported"])
    for k, c in res["C3"]["cells"].items():
        if "recovered" in c:
            out[f"C3.{k}.recovered"] = ("recovery", c["recovered"])
    out["C4.supported"] = ("recovery", res["C4"]["all_decoders"]["supported"])
    out["C5.a_TSSVM"] = ("recovery", res["C5"]["a_supported_TSSVM"])
    out["C5.c_TSSVM"] = ("recovery", res["C5"]["c_supported_TSSVM"])
    for d, c in res["C5"]["b_harm_minus_help_logit"].items():
        out[f"C5.b_{d}"] = ("recovery", c.get("supported"))
    return out


def classical_tau_vectors(units: list[dict], field: str) -> dict:
    """Participant vectors behind each tau decision (for paired HTc - R differences)."""
    col = lambda tag, d: np.array([u[tag, d, Q][field] for u in units])                  # noqa: E731
    out = {"C0.supported": np.mean([col("G500", d) for d in PILOT], axis=0)}
    for d in SIX:
        if all(("W500", d, Q) in u for u in units):
            out[f"C1.W500|{d}.supported"] = col("W500", d)
    for t in ("W1000", "N2000", "Sout"):
        for d in PILOT:
            if all((t, d, Q) in u for u in units):
                out[f"C1.{t}|{d}.p<0.05"] = col(t, d)
                out[f"C1.{t}|{d}.sign"] = col(t, d)
    return out


# ========================================================================================================= networks
MODELS = ("EEGNet", "Shallow")
PAIRS = (("W500", "G500"), ("W1000", "G1000"), ("N2000", "G2000"))
EPOCHS = (10, 25, 50, 75, 100)


def network_participant(u: dict) -> dict:
    y, flip, dose = u["y"].astype(np.int64), u["flip"].astype(bool), u["dose"]
    out = {}
    for key in [k for k in u if k.endswith("__pred")]:
        tag, m = key.split("__")[:2]
        out[tag, m] = unit_cell(u[key], y, u[f"{tag}__trial"].astype(np.int64), flip, dose, Q)
    return out


def _unpack(u: dict, key: str) -> np.ndarray:
    n_w = u[f"{key.split('__')[0]}__trial"].size
    return np.unpackbits(u[key], axis=-1, count=n_w).astype(bool)


def select_epochs(P: np.ndarray, assigned: np.ndarray, fold: np.ndarray, trial: np.ndarray):
    """'Best test epoch' predictions S and the leave-own-trial-out S0 (network-analysis definition; ties -> earliest epoch)."""
    E, R, n_w = P.shape
    ok = (P == assigned[None].astype(bool))
    s, s0 = np.zeros((R, n_w), dtype=np.int8), np.zeros((R, n_w), dtype=np.int8)
    for k in np.unique(fold):
        idx = np.flatnonzero(fold == k)
        tr, inv = np.unique(trial[idx], return_inverse=True)
        onehot = np.zeros((idx.size, tr.size))
        onehot[np.arange(idx.size), inv] = 1.0
        per_trial = ok[:, :, idx].astype(np.float64) @ onehot
        total = per_trial.sum(axis=2)
        best = total.argmax(axis=0)
        best_loo = (total[:, :, None] - per_trial).argmax(axis=0)
        for r in range(R):
            s[r, idx] = P[best[r], r, idx]
            s0[r, idx] = P[best_loo[r, inv], r, idx]
    return s, s0


def network_epoch_participant(u: dict) -> dict:
    y, flip, dose = u["y"].astype(np.int64), u["flip"].astype(bool), u["dose"]
    out = {}
    for m in MODELS:
        if f"G500__{m}__predep" in u and f"W500__{m}__predep" in u:
            pg, pw = _unpack(u, f"G500__{m}__predep"), _unpack(u, f"W500__{m}__predep")
            tg, tw = u["G500__trial"].astype(np.int64), u["W500__trial"].astype(np.int64)
            for e in EPOCHS:
                if e <= pg.shape[0]:
                    out["ep", e, "g", m] = unit_cell(pg[e - 1].astype(np.int8), y, tg, flip, dose, Q)
                    out["ep", e, "w", m] = unit_cell(pw[e - 1].astype(np.int8), y, tw, flip, dose, Q)
        if f"G500__{m}__predep" in u:
            trial, fold = u["G500__trial"].astype(np.int64), u["G500__fold"].astype(np.int64)
            P = _unpack(u, f"G500__{m}__predep")
            assigned = (y[trial][None, :] ^ flip[:, trial].astype(np.int64))
            s, s0 = select_epochs(P, assigned, fold, trial)
            out["S", m] = unit_cell(s, y, trial, flip, dose, Q)
            out["S0", m] = unit_cell(s0, y, trial, flip, dose, Q)
            out["fin", m] = unit_cell(P[-1].astype(np.int8), y, trial, flip, dose, Q)
    return out


def _network_est(c: dict) -> dict:
    e = scoring.recovery(c["a_cong"], c["a_conf"], c["a0"], c["n_cong"] * c["w"], c["n_conf"] * c["w"], a0_rows(c))
    tau, a0 = c["tau"], c["a0"]
    ok = tau < 1.0
    # MIX, L0, U0 use the cell's tau (as historically); recovery() used a_cong - a_conf, identical unless a variant
    e["MIX"] = c["a_conf"] / (1.0 - tau) if ok else float("nan")
    e["L0"], e["U0"] = a0 - 0.5 * tau, (a0 - tau) / (1.0 - tau) if ok else float("nan")
    e["se_L0"] = 0.5 * c["se_tau"]
    e["se_U0"] = c["se_tau"] * (1.0 - a0) / (1.0 - tau) ** 2 if ok else float("nan")
    e["dominated"] = bool(tau > 0.60 or c["a_cong"] > 0.98 or c["a_conf"] < 0.02)
    return e


def _err(v, ref) -> dict:
    e = np.asarray(v, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    return {"error": mean_ci(e), "mae": float(np.nanmean(np.abs(e)))}


def _psi_boot(ref: dict, lo: dict, hi: dict) -> dict:
    rng = np.random.default_rng(1901)
    n = next(iter(ref.values())).size
    idx = rng.integers(0, n, size=(10_000, n))
    out, bs = {}, {}
    for m in ref:
        num, den = ref[m] - lo[m], hi[m] - lo[m]
        out[m] = float(num.mean() / den.mean())
        bs[m] = num[idx].mean(axis=1) / den[idx].mean(axis=1)
        out[f"{m}_boot_ci95"] = [float(np.percentile(bs[m], 2.5)), float(np.percentile(bs[m], 97.5))]
    if all(m in bs for m in MODELS):
        d = bs["Shallow"] - bs["EEGNet"]
        out["Shallow_minus_EEGNet"] = {"estimate": out["Shallow"] - out["EEGNet"], "boot_p05": float(np.percentile(d, 5)),
                                       "boot_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                       "supported": bool(np.percentile(d, 5) > 0)}
    return out


def network_final(units: list[dict], v: str) -> dict:
    units = [{k: variant(c, v) for k, c in u.items()} for u in units]
    n = len(units)
    keys = [k for k in units[0] if all(k in u for u in units)]
    have = lambda tag, m: (tag, m) in keys                                                 # noqa: E731
    col = lambda k, f: np.array([u[k][f] for u in units])                                 # noqa: E731
    res = {"n_participants": n}
    g = [("G500", m) for m in MODELS if have("G500", m)]
    ci = mean_ci(np.mean([col(k, "tau") for k in g], axis=0))
    clean = {}
    for k in sorted(keys):
        if k[0].startswith("G"):
            p = col(k, "p_run")
            clean["|".join(k)] = {"tau": mean_ci(col(k, "tau")), "a0": mean_ci(col(k, "a0")), "a_at_dose": mean_ci(col(k, "a_all")),
                                  "dose_drop": one_sided(col(k, "a0") - col(k, "a_all")),
                                  "run_level_rejection_upper_05": float(np.nanmean(p < 0.05)),
                                  "run_level_rejection_lower_05": float(np.nanmean(p > 0.95))}
    res["H0"] = {"primary_tau_mean_over_networks_G500": ci, "margin": 0.010, "supported": inside(ci, 0.010),
                 "trial_grouped_cells": clean}
    leaky, store = {}, {}
    for tag, ref_tag in PAIRS:
        for m in MODELS:
            if not (have(tag, m) and have(ref_tag, m)):
                continue
            k, kr = (tag, m), (ref_tag, m)
            ref, ref_q, a0, tau = col(kr, "a0"), col(kr, "a_all"), col(k, "a0"), col(k, "tau")
            est = [_network_est(u[k]) for u in units]
            e = {nm: np.array([x[nm] for x in est]) for nm in ("E_star", "MIX", "MID", "L0", "U0", "se_L0", "se_U0")}
            dom = int(sum(x["dominated"] for x in est))
            brk = (col(k, "a_conf") <= ref) & (ref <= a0)
            lo_ok, hi_ok = one_sided(ref - e["L0"]), one_sided(e["U0"] - ref)
            ins = (e["L0"] <= ref) & (ref <= e["U0"])
            ins_w = (e["L0"] - 1.645 * e["se_L0"] <= ref) & (ref <= e["U0"] + 1.645 * e["se_U0"])
            leaky[f"{tag}|{m}"] = {
                "reference": mean_ci(ref), "reference_at_dose": mean_ci(ref_q), "leaky_a0": mean_ci(a0),
                "a_cong": mean_ci(col(k, "a_cong")), "a_conf": mean_ci(col(k, "a_conf")),
                "tau": one_sided(tau), "run_level_detection_rate": float(np.nanmean(col(k, "p_run") < 0.05)),
                "n_identity_dominated": dom, "identity_dominated_cell": bool(dom > n / 2),
                "bracket_share": float(brk.mean()), "bracket_supported": bool(brk.mean() >= 0.90),
                "leaky": _err(a0, ref), "E_star": _err(e["E_star"], ref), "MIX": _err(e["MIX"], ref), "MID": _err(e["MID"], ref),
                "L0": _err(e["L0"], ref), "U0": _err(e["U0"], ref),
                "D": one_sided(np.abs(a0 - ref) - np.abs(e["E_star"] - ref)),
                "D_mix": one_sided(np.abs(a0 - ref) - np.abs(e["MIX"] - ref)),
                "MIX_minus_reference_at_dose": one_sided(e["MIX"] - ref_q),
                "E_star_minus_reference_at_dose": mean_ci(e["E_star"] - ref_q),
                "dose_drop_reference": one_sided(ref - ref_q),
                "interval": {"ref_minus_L0": lo_ok, "U0_minus_ref": hi_ok, "p_cell": max(lo_ok["p_greater"], hi_ok["p_greater"]),
                             "width": mean_ci(e["U0"] - e["L0"]), "share_inside": float(ins.mean()),
                             "share_inside_widened": float(ins_w.mean()),
                             "share_below_L0": float((ref < e["L0"]).mean()), "share_above_U0": float((ref > e["U0"]).mean()),
                             "p_wrong_side_below_L0": one_sided(e["L0"] - ref)["p_greater"],
                             "p_wrong_side_above_U0": one_sided(ref - e["U0"])["p_greater"]}}
            store[tag, m] = {"ref": ref, "L0": e["L0"], "U0": e["U0"], "tau": tau}
    for tag, _ in PAIRS:
        ms = [m for m in MODELS if f"{tag}|{m}" in leaky]
        if not ms:
            continue
        h1 = holm({m: leaky[f"{tag}|{m}"]["tau"]["p_greater"] for m in ms})
        h3 = holm({m: leaky[f"{tag}|{m}"]["D"]["p_greater"] for m in ms if not leaky[f"{tag}|{m}"]["identity_dominated_cell"]})
        h4b = holm({m: leaky[f"{tag}|{m}"]["MIX_minus_reference_at_dose"]["p_greater"] for m in ms})
        h5 = holm({m: leaky[f"{tag}|{m}"]["interval"]["p_cell"] for m in ms})
        for m in ms:
            c = leaky[f"{tag}|{m}"]
            c["tau"].update({"holm_p": h1[m], "supported": bool(h1[m] < 0.05)})
            rule_ii = lambda s, c=c: bool(s["mae"] <= 0.5 * c["leaky"]["mae"] and abs(s["error"]["mean"]) <= 0.030)  # noqa: E731
            if m in h3:
                c["E_star"].update({"holm_p_D": h3[m], "rule_i": bool(h3[m] < 0.05), "rule_ii": rule_ii(c["E_star"]),
                                    "recovered": bool(h3[m] < 0.05 and rule_ii(c["E_star"]))})
            c["MIX"].update({"rule_ii": rule_ii(c["MIX"]), "exceeds_reference_at_dose_holm_p": h4b[m],
                             "exceeds_reference_at_dose": bool(h4b[m] < 0.05)})
            c["interval"].update({"holm_p": h5[m], "supported": bool(h5[m] < 0.05)})
        wrong = holm({f"{m}|{s}": leaky[f"{tag}|{m}"]["interval"][f"p_wrong_side_{s}"] for m in ms for s in ("below_L0", "above_U0")})
        for m in ms:
            leaky[f"{tag}|{m}"]["interval"]["contradicted"] = bool(min(wrong[f"{m}|below_L0"], wrong[f"{m}|above_U0"]) < 0.05)
            leaky[f"{tag}|{m}"]["interval"]["wrong_side_holm_p"] = {s: wrong[f"{m}|{s}"] for s in ("below_L0", "above_U0")}
        sel = {m: store[tag, m] for m in ms}
        res.setdefault("H6_selectivity", {})[tag] = _psi_boot({m: x["ref"] for m, x in sel.items()},
                                                              {m: x["L0"] for m, x in sel.items()}, {m: x["U0"] for m, x in sel.items()})
    res["leaky_cells"] = leaky
    h7, ps = {}, {}
    for m in MODELS:
        if all((t, m) in store for t in ("W500", "W1000", "N2000")):
            for name, x in (("W500_minus_W1000", store["W500", m]["tau"] - store["W1000", m]["tau"]),
                            ("W1000_minus_N2000", store["W1000", m]["tau"] - store["N2000", m]["tau"]),
                            ("N2000", store["N2000", m]["tau"])):
                h7[f"{m}|{name}"] = one_sided(x)
                ps[f"{m}|{name}"] = h7[f"{m}|{name}"]["p_greater"]
    for k, p in holm(ps).items():
        h7[k].update({"holm_p": p, "supported": bool(p < 0.05)})
    res["H7_leak_strength"] = h7
    return res


def network_epochs(units: list[dict], v: str) -> dict:
    units = [{k: variant(c, v) for k, c in u.items()} for u in units]
    n = len(units)
    res = {"n_participants": n}
    h8 = {}
    for m in MODELS:
        if not all(("ep", 100, "g", m) in u for u in units):
            continue
        tab, tau_w = {}, {}
        for e in EPOCHS:
            if not all(("ep", e, "g", m) in u for u in units):
                continue
            g = [u["ep", e, "g", m] for u in units]
            w = [u["ep", e, "w", m] for u in units]
            ref = np.array([c["a0"] for c in g])
            a0 = np.array([c["a0"] for c in w])
            est = [_network_est(c) for c in w]
            tau_w[e] = np.array([c["tau"] for c in w])
            tab[str(e)] = {"reference": mean_ci(ref), "tau_G500": mean_ci([c["tau"] for c in g]),
                           "leaky_a0": mean_ci(a0), "inflation": mean_ci(a0 - ref), "tau_W500": mean_ci(tau_w[e]),
                           **{nm: _err([x[nm] for x in est], ref) for nm in ("E_star", "MIX", "L0", "U0")}}
        if 25 in tau_w and 100 in tau_w:
            tab["tau_W500_epoch100_minus_epoch25"] = one_sided(tau_w[100] - tau_w[25])
        h8[m] = tab
    res["H8_training_budget"] = h8
    h9, p_tau = {}, {}
    for m in MODELS:
        if not all(("S", m) in u for u in units):
            continue
        cs, c0, fin = [u["S", m] for u in units], [u["S0", m] for u in units], [u["fin", m] for u in units]
        a_s, a_0, a_f = (np.array([c["a0"] for c in x]) for x in (cs, c0, fin))
        est = [_network_est(c) for c in cs]
        tau_s = np.array([c["tau"] for c in cs])
        h9[m] = {"A0_S": mean_ci(a_s), "A0_S_leave_own_trial_out": mean_ci(a_0), "A0_final_epoch": mean_ci(a_f),
                 "inflation_S_minus_leave_own_trial_out": one_sided(a_s - a_0),
                 "S_minus_final_epoch": mean_ci(a_s - a_f), "leave_own_trial_out_minus_final_epoch": mean_ci(a_0 - a_f),
                 "tau_S": one_sided(tau_s), "tau_S_leave_own_trial_out": mean_ci([c["tau"] for c in c0]),
                 "run_level_detection_rate_S": float(np.nanmean(np.array([c["p_run"] for c in cs]) < 0.05)),
                 "run_level_rejection_rate_leave_own_trial_out": float(np.nanmean(np.array([c["p_run"] for c in c0]) < 0.05)),
                 **{nm: _err([x[nm] for x in est], a_0) for nm in ("E_star", "MIX", "L0", "U0")},
                 "half_tau_minus_inflation": mean_ci(0.5 * tau_s - (a_s - a_0))}
        p_tau[m] = h9[m]["tau_S"]["p_greater"]
    for m, p in holm(p_tau).items():
        h9[m]["tau_S"].update({"holm_p": p, "supported": bool(p < 0.05)})
    res["H9_best_test_epoch"] = h9
    return res


def network_decisions(fin: dict, ep: dict) -> dict:
    out = {"H0.supported": ("tau", fin["H0"]["supported"])}
    for k, c in fin["H0"]["trial_grouped_cells"].items():
        out[f"H0.{k}.rejection_upper"] = ("rate", c["run_level_rejection_upper_05"])
    for k, c in fin["leaky_cells"].items():
        out[f"leaky.{k}.tau_supported"] = ("tau", c["tau"]["supported"])
        out[f"leaky.{k}.detection_rate"] = ("rate", c["run_level_detection_rate"])
        out[f"leaky.{k}.bracket_supported"] = ("recovery", c["bracket_supported"])
        if "recovered" in c["E_star"]:
            out[f"leaky.{k}.E_star_recovered"] = ("recovery", c["E_star"]["recovered"])
        out[f"leaky.{k}.MIX_rule_ii"] = ("recovery", c["MIX"]["rule_ii"])
        out[f"leaky.{k}.interval_supported"] = ("recovery", c["interval"]["supported"])
        out[f"leaky.{k}.interval_contradicted"] = ("recovery", c["interval"]["contradicted"])
    for k, c in fin["H7_leak_strength"].items():
        out[f"H7.{k}.supported"] = ("tau", c["supported"])
    for m, c in ep.get("H9_best_test_epoch", {}).items():
        out[f"H9.{m}.tau_S_supported"] = ("tau", c["tau_S"]["supported"])
        out[f"H9.{m}.detection_rate_S"] = ("rate", c["run_level_detection_rate_S"])
        out[f"H9.{m}.rejection_rate_S0"] = ("rate", c["run_level_rejection_rate_leave_own_trial_out"])
    return out


def network_tau_vectors(units: list[dict], ep_units: list[dict], field: str) -> dict:
    out = {"H0.supported": np.mean([np.array([u["G500", m][field] for u in units]) for m in MODELS], axis=0)}
    for tag, _ in PAIRS:
        for m in MODELS:
            if all((tag, m) in u for u in units):
                out[f"leaky.{tag}|{m}.tau_supported"] = np.array([u[tag, m][field] for u in units])
    for m in MODELS:
        if all((t, m) in u for u in units for t in ("W500", "W1000", "N2000")):
            v = {t: np.array([u[t, m][field] for u in units]) for t in ("W500", "W1000", "N2000")}
            out[f"H7.{m}|W500_minus_W1000.supported"] = v["W500"] - v["W1000"]
            out[f"H7.{m}|W1000_minus_N2000.supported"] = v["W1000"] - v["N2000"]
            out[f"H7.{m}|N2000.supported"] = v["N2000"]
        if ep_units and all(("S", m) in u for u in ep_units):
            out[f"H9.{m}.tau_S_supported"] = np.array([u["S", m][field] for u in ep_units])
    return out


# ======================================================= segment-level protocol (DEAP) and natural copies (HS-Stroke)
def _ratio_boot(num, den, seed=1901, boot=10_000) -> dict:
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, num.size, size=(boot, num.size))
    b = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return {"estimate": float(num.mean() / den.mean()), "boot_ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def _os(x):
    return one_sided(x, with_t=False, with_less=True)


def leaky_cell(cs: list[dict], refs: list[dict], e_star: list | None = None) -> dict:
    """Segment-level / natural-copy leaky cell against its reference counterpart, the route without the declared own-label path (lists aligned by participant).
    e_star: per-participant E* values replacing the cell's own (sensitivity RA-3 only)."""
    n = len(cs)
    ref, ref_q = np.array([r["a0"] for r in refs]), np.array([r["a_all"] for r in refs])
    a0, tau = np.array([c["a0"] for c in cs]), np.array([c["tau"] for c in cs])
    a_conf = np.array([c["a_conf"] for c in cs])
    est = [_network_est({**c, "se_tau": c.get("se_tau", float("nan"))}) for c in cs]
    e = {k: np.array([x[k] for x in est]) for k in ("E_star", "MIX", "L0", "U0")}
    if e_star is not None:
        e["E_star"] = np.asarray(e_star, dtype=np.float64)
    dom = int(sum(x["dominated"] for x in est))
    lo, hi = _os(ref - e["L0"]), _os(e["U0"] - ref)
    out = {"n": n, "reference": mean_ci(ref), "reference_at_dose": mean_ci(ref_q), "leaky_a0": mean_ci(a0),
           "inflation": _os(a0 - ref), "tau": _os(tau), "tau_reference_pipeline": mean_ci([r["tau"] for r in refs]),
           "run_level_detection_rate": float(np.nanmean(np.array([c["p_run"] for c in cs]) < 0.05)),
           "run_level_rejection_rate_reference": float(np.nanmean(np.array([r["p_run"] for r in refs]) < 0.05)),
           "n_identity_dominated": dom, "identity_dominated_cell": bool(dom > n / 2),
           "leaky": _err(a0, ref), "E_star": _err(e["E_star"], ref), "MIX": _err(e["MIX"], ref),
           "L0": _err(e["L0"], ref), "U0": _err(e["U0"], ref),
           "MIX_minus_reference_at_dose": _os(e["MIX"] - ref_q), "dose_drop_reference": _os(ref - ref_q),
           "help_at_dose": mean_ci(np.array([c["a_cong"] for c in cs]) - ref_q), "harm_at_dose": mean_ci(ref_q - a_conf),
           "harm_over_tau": _ratio_boot(ref_q - a_conf, tau),
           "selectivity_psi": _ratio_boot(ref - e["L0"], np.where(np.isfinite(e["U0"]), e["U0"], e["L0"]) - e["L0"]),
           "interval": {"ref_minus_L0": lo, "U0_minus_ref": hi, "width": mean_ci(e["U0"] - e["L0"]),
                        "share_inside": float(np.nanmean((e["L0"] <= ref) & (ref <= e["U0"]))),
                        "supported": bool(max(lo["p_greater"], hi["p_greater"]) < 0.05),
                        "contradicted": bool(min(lo["p_less"], hi["p_less"]) < 0.025)}}
    for name in ("E_star", "MIX"):
        out[name]["rule_ii"] = bool(out[name]["mae"] <= 0.5 * out["leaky"]["mae"] and abs(out[name]["error"]["mean"]) <= 0.030)
    return out


def c_participant(u: dict, q: float) -> dict:
    y, flip, dose = u["y"].astype(np.int64), u["flip"].astype(bool), u["dose"]
    out = {}
    for key in [k for k in u if k.endswith("__pred")]:
        tag, d = key.split("__")[:2]
        out[tag, d] = unit_cell(u[key], y, u[f"{tag}__trial"].astype(np.int64), flip, dose, q)
    return out


def module_c(per: list[dict], ys: list[np.ndarray], v: str, margin: float = 0.030) -> dict:
    per = [{k: variant(c, v) for k, c in u.items()} for u in per]
    n = len(per)
    decs = sorted({k[1] for k in per[0]})
    maj = [max(y.mean(), 1 - y.mean()) for y in ys]
    res = {"n_participants": n, "majority_class_share": mean_ci(maj), "cells": {}}
    ci = mean_ci(np.mean([[c["DG", d]["tau"] for c in per] for d in decs], axis=0))
    res["C_H0"] = {"tau_DG_mean_over_decoders": ci, "margin": margin, "supported": inside(ci, margin)}
    for d in decs:
        res["cells"][f"DW|{d}"] = leaky_cell([c["DW", d] for c in per], [c["DG", d] for c in per])
    for name in ("tau", "inflation"):
        for d, p in holm({d: res["cells"][f"DW|{d}"][name]["p_greater"] for d in decs}).items():
            res["cells"][f"DW|{d}"][name].update({"holm_p": p, "supported": bool(p < 0.05)})
    return res


def c_decisions(res: dict) -> dict:
    out = {"C_H0.supported": ("tau", res["C_H0"]["supported"])}
    for k, c in res["cells"].items():
        out[f"{k}.tau_supported"] = ("tau", c["tau"]["supported"])
        out[f"{k}.detection_rate"] = ("rate", c["run_level_detection_rate"])
        out[f"{k}.rejection_rate_reference"] = ("rate", c["run_level_rejection_rate_reference"])
        out[f"{k}.interval_supported"] = ("recovery", c["interval"]["supported"])
        out[f"{k}.interval_contradicted"] = ("recovery", c["interval"]["contradicted"])
        out[f"{k}.E_star_rule_ii"] = ("recovery", c["E_star"]["rule_ii"])
        out[f"{k}.MIX_rule_ii"] = ("recovery", c["MIX"]["rule_ii"])
    return out


def c_tau_vectors(per: list[dict], field: str) -> dict:
    decs = sorted({k[1] for k in per[0]})
    out = {"C_H0.supported": np.mean([[c["DG", d][field] for c in per] for d in decs], axis=0)}
    for d in decs:
        out[f"DW|{d}.tau_supported"] = np.array([c["DW", d][field] for c in per])
    return out


def d_participant(u: dict) -> dict:
    y, dose = u["y"].astype(np.int64), u["dose"]
    n = y.size
    idx = np.arange(n)
    has_copy = u["copies_of_row"] > 1
    per, strat = {}, {}
    for key in [k for k in u if k.endswith("__pred")]:
        tag, unit, d = key.split("__")[:3]
        f = u[f"flip__{unit}"].astype(bool)
        per[tag, unit, d] = unit_cell(u[key], y, idx, f, dose, Q)
        for name, msk in (("with_copies", has_copy), ("single", ~has_copy)):
            if msk.sum() > 20:
                sub = np.flatnonzero(msk)
                strat[tag, unit, d, name] = unit_cell(u[key][:, sub], y[sub], np.arange(sub.size), f[:, sub], dose, Q)
    return {"per": per, "strat": strat, "rows": n, "waves": int(u["wave"].max()) + 1, "share": float(has_copy.mean())}


def module_d(parts: list[dict], v: str) -> dict:
    parts = [{**p, "per": {k: variant(c, v) for k, c in p["per"].items()},
              "strat": {k: variant(c, v) for k, c in p["strat"].items()}} for p in parts]
    res = {"n_participants": len(parts), "cells": {}, "by_copies": {},
           "rows": {"rows_per_participant": mean_ci([p["rows"] for p in parts]),
                    "waveforms_per_participant": mean_ci([p["waves"] for p in parts]),
                    "share_of_rows_with_a_copy": mean_ci([p["share"] for p in parts])}}
    decs = sorted({k[2] for k in parts[0]["per"]})
    for d in decs:
        for unit in ("row", "waveform"):
            c = leaky_cell([p["per"]["HR", unit, d] for p in parts], [p["per"]["HG", unit, d] for p in parts])
            c["tau_ci"] = mean_ci([p["per"]["HR", unit, d]["tau"] for p in parts])
            c["tau_inside_1pp"] = inside(c["tau_ci"], 0.010)
            c["tau_reference_inside_1pp"] = inside(c["tau_reference_pipeline"], 0.010)
            res["cells"][f"HR|{unit}|{d}"] = c
        for name in ("with_copies", "single"):
            for unit in ("row", "waveform"):
                k = ("HR", unit, d, name)
                if all(k in p["strat"] for p in parts):
                    kg = ("HG", unit, d, name)
                    res["by_copies"][f"HR|{unit}|{d}|{name}"] = {
                        "tau": mean_ci([p["strat"][k]["tau"] for p in parts]),
                        "inflation": mean_ci(np.array([p["strat"][k]["a0"] for p in parts]) - np.array([p["strat"][kg]["a0"] for p in parts]))}
    for unit, name in (("row", "inflation"), ("waveform", "tau")):
        for d, p in holm({d: res["cells"][f"HR|{unit}|{d}"][name]["p_greater"] for d in decs}).items():
            res["cells"][f"HR|{unit}|{d}"][name].update({"holm_p": p, "supported": bool(p < 0.05)})
    return res


def d_decisions(res: dict) -> dict:
    out = {}
    for k, c in res["cells"].items():
        unit = k.split("|")[1]
        out[f"{k}.tau_inside_1pp"] = ("tau", c["tau_inside_1pp"])
        out[f"{k}.tau_reference_inside_1pp"] = ("tau", c["tau_reference_inside_1pp"])
        if unit == "waveform":
            out[f"{k}.tau_supported"] = ("tau", c["tau"]["supported"])
        out[f"{k}.detection_rate"] = ("rate", c["run_level_detection_rate"])
        out[f"{k}.rejection_rate_reference"] = ("rate", c["run_level_rejection_rate_reference"])
        out[f"{k}.interval_supported"] = ("recovery", c["interval"]["supported"])
        out[f"{k}.interval_contradicted"] = ("recovery", c["interval"]["contradicted"])
    return out


def d_tau_vectors(parts: list[dict], field: str) -> dict:
    out = {}
    decs = sorted({k[2] for k in parts[0]["per"]})
    for d in decs:
        for unit in ("row", "waveform"):
            hr = np.array([p["per"]["HR", unit, d][field] for p in parts])
            hg = np.array([p["per"]["HG", unit, d][field] for p in parts])
            out[f"HR|{unit}|{d}.tau_inside_1pp"] = hr
            out[f"HR|{unit}|{d}.tau_reference_inside_1pp"] = hg
            if unit == "waveform":
                out[f"HR|{unit}|{d}.tau_supported"] = hr
    return out


# ======================================================================================= low-dose and exact-count flips
def f_cells(u: dict, q: float, tags=("G500", "W500")) -> dict:
    y, flip, dose = u["y"].astype(np.int64), u["flip"].astype(bool), u["dose"]
    out = {}
    for key in [k for k in u if k.endswith("__pred") and k.split("__")[0] in tags]:
        tag, d = key.split("__")[:2]
        out[tag, d] = unit_cell(u[key], y, u[f"{tag}__trial"].astype(np.int64), flip, dose, q)
    return out


def module_f1(b: list[dict], lo: list[dict], v: str) -> dict:
    b = [{k: variant(c, v) for k, c in u.items()} for u in b]
    lo = [{k: variant(c, v) for k, c in u.items()} for u in lo]
    decs = sorted({k[1] for k in lo[0]})
    f1 = {"n_participants": len(lo), "cells": {}}
    ps = {}
    for d in decs:
        hi_cell = leaky_cell([c["W500", d] for c in b], [c["G500", d] for c in b])
        lo_cell = leaky_cell([c["W500", d] for c in lo], [c["G500", d] for c in lo])
        mix = lambda cs: np.array([_network_est({**c, "se_tau": float("nan")})["MIX"] for c in cs])  # noqa: E731
        ref_b, ref_l = np.array([c["G500", d]["a0"] for c in b]), np.array([c["G500", d]["a0"] for c in lo])
        diff = (mix([c["W500", d] for c in lo]) - ref_l) - (mix([c["W500", d] for c in b]) - ref_b)
        f1["cells"][d] = {"dose_0.0125": lo_cell, "dose_0.05": hi_cell, "MIX_error_low_minus_MIX_error_0.05": _os(diff),
                          "tau_G500_low_dose": mean_ci([c["G500", d]["tau"] for c in lo]),
                          "dose_drop_below_0.6pp": bool(lo_cell["dose_drop_reference"]["mean"] < 0.006)}
        if d in ("TSLR", "TSSVM"):
            ps[d] = f1["cells"][d]["MIX_error_low_minus_MIX_error_0.05"]["p_greater"]
    for d, p in holm(ps).items():
        f1["cells"][d]["MIX_error_low_minus_MIX_error_0.05"].update({"holm_p": p, "supported": bool(p < 0.05)})
    return f1


def module_f3(e_by_q: dict, b_by_q: dict, v: str) -> dict:
    f3 = {"n_participants": len(next(iter(e_by_q.values()))), "doses": {}}
    for q in (0.05, 0.5):
        e = [{k: variant(c, v) for k, c in u.items()} for u in e_by_q[q]]
        b = [{k: variant(c, v) for k, c in u.items()} for u in b_by_q[q]]
        decs = sorted({k[1] for k in e[0]})
        row, ps = {}, {}
        for d in decs:
            te, tb = np.array([c["G500", d]["tau"] for c in e]), np.array([c["G500", d]["tau"] for c in b])
            row[d] = {"tau_exact_count": _os(-te), "tau_exact_count_ci": mean_ci(te), "tau_independent_ci": mean_ci(tb),
                      "difference_exact_minus_independent": mean_ci(te - tb)}
            ps[d] = row[d]["tau_exact_count"]["p_greater"]
        for d, p in holm(ps).items():
            row[d]["tau_exact_count"].update({"holm_p_negative": p, "negative_supported": bool(p < 0.05)})
        f3["doses"][str(q)] = row
    return f3


def f_decisions(f1: dict | None, f3: dict | None) -> dict:
    out = {}
    if f1:
        for d, c in f1["cells"].items():
            out[f"F1.{d}.tau_low_dose_sign"] = ("tau", bool(c["tau_G500_low_dose"]["mean"] > 0))
            out[f"F1.{d}.W500_tau_supported_low"] = ("tau", bool(c["dose_0.0125"]["tau"]["p_greater"] < 0.05))
            if "supported" in c["MIX_error_low_minus_MIX_error_0.05"]:
                out[f"F1.{d}.MIX_error_growth"] = ("recovery", c["MIX_error_low_minus_MIX_error_0.05"]["supported"])
    if f3:
        for q, row in f3["doses"].items():
            for d, c in row.items():
                out[f"F3.{q}.{d}.negative_supported"] = ("tau", c["tau_exact_count"]["negative_supported"])
    return out


# ------------------------------------------------------------------------------------------------ leaf compare
def compare(mine, theirs, path="", tol=1e-9, out=None) -> dict:
    """Leaf comparison over keys present in both; also lists historical leaves absent from mine."""
    if out is None:
        out = {"compared": 0, "mismatches": [], "max_abs_diff": 0.0, "historical_only": [], "mine_only": 0}
    if isinstance(theirs, dict) and isinstance(mine, dict):
        for k, v in theirs.items():
            if k in mine:
                compare(mine[k], v, f"{path}.{k}" if path else str(k), tol, out)
            else:
                out["historical_only"].append(f"{path}.{k}" if path else str(k))
        out["mine_only"] += sum(1 for k in mine if k not in theirs)
        return out
    if isinstance(theirs, list) and isinstance(mine, (list, tuple, np.ndarray)):
        if len(theirs) != len(mine):
            out["mismatches"].append({"path": path, "why": "length"})
            return out
        for i, (a, b) in enumerate(zip(mine, theirs)):
            compare(a, b, f"{path}[{i}]", tol, out)
        return out
    out["compared"] += 1
    if isinstance(theirs, bool) or isinstance(mine, (bool, np.bool_)):
        if bool(mine) != bool(theirs) or (theirs is None) != (mine is None):
            out["mismatches"].append({"path": path, "mine": mine, "theirs": theirs})
        return out
    if theirs is None or mine is None:
        if not (theirs is None and mine is None):
            out["mismatches"].append({"path": path, "mine": mine, "theirs": theirs})
        return out
    if isinstance(theirs, str):
        if str(mine) != theirs:
            out["mismatches"].append({"path": path, "mine": str(mine), "theirs": theirs})
        return out
    a, b = float(mine), float(theirs)
    if np.isnan(a) and np.isnan(b):
        return out
    if isinstance(theirs, int) and not isinstance(theirs, bool):
        if a != b:
            out["mismatches"].append({"path": path, "mine": a, "theirs": b})
        return out
    d = abs(a - b) if np.isfinite(a) and np.isfinite(b) else (0.0 if a == b else float("inf"))
    out["max_abs_diff"] = max(out["max_abs_diff"], d)
    if d > tol:
        out["mismatches"].append({"path": path, "mine": a, "theirs": b, "abs_diff": d})
    return out
