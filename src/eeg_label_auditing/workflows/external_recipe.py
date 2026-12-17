"""External-recipe specificity case: the MNE-Python CSP+LDA example applied to Dreyer2023 (CPU).

external-recipe-run      per participant: refit 0 twice (determinism), LD refits 1-10 (q = 0.05) and IRL refits 1-10
                         (q = 0.5) from stream [2103, participant, round(100 q)]; pipeline A as written (epochs cropped
                         to 1-2 s after the cue; 10 shuffle splits, test size 0.2, seed 42) and pipeline B, an injected
                         positive control (five overlapping crops per epoch split as independent items). A fit that
                         raises gives no prediction for that split; the participant is then excluded from that pipeline.
                         The reported run used the 83 eligible participants (--eligible; without it the command stops:
                         every participant with six runs would be 86). With 10 shuffle splits of test size 0.2, 27 of 240
                         trials of a participant can stay untested; they are counted and left out of the trial scores.
                         The failure rule was adopted after the first failed fit and before any outcome was read.
external-recipe-analyse  trial scores against the true label; LD (RR, pooled tau) and IRL decisions; cohort one-sided
                         tests with Holm over the two audits; reading 'discordant' / 'concordant specificity' /
                         'inconclusive (precision)' against a 1-point margin; the reading is interpretable only if B is
                         detected by both audits.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import designs as sd
from .. import recipe_adapter as ad
from .. import matched as e1
from .. import runtime, scoring, stats, units
from ..data import dreyer2023

PARAMS = {"runs": "run0,run0,LD1-10,IRL1-10", "q": [0.05, 0.5], "stream": 2103, "pipelines": ["A_asis", "B_injected"],
          "failure_rule": "a raising fit gives no prediction; participant excluded from that pipeline"}
MARGIN = 0.010


def participant(pid: int, run_paths: list) -> dict:
    runtime.quiet_known_warnings()
    clock = runtime.Clock()
    prep = ad.prepare(run_paths)
    y, X, C, ct = prep["y"], prep["X"], prep["crops"], prep["crop_trial"]
    n = y.size
    flips = np.vstack([np.zeros((2, n), dtype=bool), sd.e3_flips(n, pid, 0.05, 10), sd.e3_flips(n, pid, 0.5, 10)])
    labels = np.where(flips, 1 - y[None, :], y[None, :])
    sp_a, sp_b = ad.splits(n), ad.splits(C.shape[0])
    ra = [ad.fit_predict(X, labels[r], sp_a) for r in range(labels.shape[0])]
    rb = [ad.fit_predict(C, labels[r][ct], sp_b) for r in range(labels.shape[0])]
    pa, fa = np.stack([p for p, _ in ra]), np.stack([f for _, f in ra])
    pb, fb = np.stack([p for p, _ in rb]), np.stack([f for _, f in rb])
    ref = ad.cross_val_reference(X, y)                      # known harmless warnings are filtered above
    mine = np.array([np.nan if fa[0, i] else (pa[0, i] == y[te]).mean() for i, (_, te) in enumerate(sp_a)])
    return {"y": y.astype(np.int8), "flip": flips, "A_pred": pa, "A_test": np.stack([te for _, te in sp_a]), "A_fail": fa,
            "B_pred": pb, "B_test": np.stack([te for _, te in sp_b]), "B_crop_trial": ct.astype(np.int16), "B_fail": fb,
            "cross_val_score_run0": ref, "adapter_equals_cross_val_score": np.asarray(bool(np.array_equal(ref, mine, equal_nan=True))),
            "__meta__": np.asarray(json.dumps({"params": PARAMS, "n_epochs": int(n), "n_eeg": prep["n_eeg"], **clock.read()}))}


def trial_scores(pred: np.ndarray, test: np.ndarray, unit_of_item: np.ndarray | None, y: np.ndarray, flips: np.ndarray):
    """Per refit: original-label trial score (mean over its test instances), flips, instance counts."""
    R, n = pred.shape[0], y.size
    unit = test if unit_of_item is None else unit_of_item[test]
    m = np.bincount(unit.ravel(), minlength=n).astype(np.float64)
    S = np.zeros((R, n))
    for r in range(R):
        ok = (pred[r] == y[unit]).astype(np.float64)
        S[r] = np.bincount(unit.ravel(), weights=ok.ravel(), minlength=n)
    tested = m > 0
    S[:, tested] /= m[tested]
    return S[:, tested], flips[:, tested], m[tested], int((~tested).sum())


def per_participant(z: dict, code: str) -> dict:
    y, flips = z["y"].astype(np.int64), z["flip"].astype(bool)
    unit_of = None if code == "A" else z["B_crop_trial"].astype(np.int64)
    S, B, m, untested = trial_scores(z[f"{code}_pred"], z[f"{code}_test"], unit_of, y, flips)
    ld, irl = slice(2, 12), slice(12, 22)
    c0 = S[0]
    pooled = scoring.pooled(S[ld], B[ld])
    rr = e1.rr_runs(S[ld], B[ld])
    rho = e1.assigned_runs(S[irl], B[irl])
    w = m / m.sum()
    inst_tau = ((S[ld] * ~B[ld] * w).sum() / (~B[ld] * w).sum()) - ((S[ld] * B[ld] * w).sum() / (B[ld] * w).sum())
    inst_rho = 2.0 * ((scoring.assigned_from_original(S[irl], B[irl]) * w[None, :]).sum(axis=1) - 0.5)
    return {"tau": pooled["tau"], "HTc": float(e1.htc_runs(S[ld], B[ld], 0.05, c0).mean()), "rr": rr, "rho": rho,
            "d_ld": e1.decide(rr, 10), "d_irl": e1.decide(rho, 10), "a0": float(c0.mean()),
            "determinism_identical": bool(np.array_equal(z[f"{code}_pred"][0], z[f"{code}_pred"][1])),
            "untested_trials": untested, "inst_tau": float(inst_tau), "inst_rho_mean": float(inst_rho.mean())}


def summarize(rows: list[dict]) -> dict:
    tau = stats.one_sided([r["tau"] for r in rows])
    rho = stats.one_sided([float(np.mean(r["rho"])) for r in rows])
    hp = stats.holm({"tau": tau["p_greater"], "rho": rho["p_greater"]})
    out = {"n": len(rows), "a0_run0": stats.mean_ci([r["a0"] for r in rows]), "tau_R": tau, "tau_HTc": stats.mean_ci([r["HTc"] for r in rows]),
           "rho_IRL": rho, "holm": hp, "LD_detection": e1.cohort_detection([r["d_ld"] for r in rows]),
           "IRL_detection": e1.cohort_detection([r["d_irl"] for r in rows]),
           "instance_weighted_tau": stats.mean_ci([r["inst_tau"] for r in rows]),
           "instance_weighted_rho": stats.mean_ci([r["inst_rho_mean"] for r in rows]),
           "determinism_identical_participants": int(sum(r["determinism_identical"] for r in rows)),
           "untested_trials_mean": float(np.mean([r["untested_trials"] for r in rows]))}
    if hp["tau"] < 0.05 or hp["rho"] < 0.05:
        out["as_if_no_path_reading"] = "discordant"
    elif stats.inside(tau, MARGIN):
        out["as_if_no_path_reading"] = "concordant specificity"
    else:
        out["as_if_no_path_reading"] = "inconclusive (precision)"
    out["detected_as_control"] = bool(hp["tau"] < 0.05 and hp["rho"] < 0.05)
    return out


def analyse(unit_dir: str) -> dict:
    files = units.unit_files(unit_dir, "external-recipe")
    rows, failed = {"A": [], "B": []}, {"A": [], "B": []}
    equiv, own_score = 0, []
    for f in files:
        d = units.load(f)
        equiv += int(bool(d["adapter_equals_cross_val_score"]))
        if np.isfinite(d["cross_val_score_run0"]).all():
            own_score.append(float(d["cross_val_score_run0"].mean()))
        for c in ("A", "B"):
            fails = d.get(f"{c}_fail")
            if fails is not None and fails.any():
                failed[c].append({"run0": bool(fails[:2].any()), "runs_with_failure": int(fails.any(axis=1).sum()),
                                  "failed_fits": int(fails.sum())})
                continue
            rows[c].append(per_participant(d, c))
    res = {"participants": len(files), "adapter_equals_cross_val_score_participants": equiv,
           "external_recipe_own_score_run0": stats.mean_ci(own_score), "coded": {c: summarize(rows[c]) for c in ("A", "B")},
           "recipe_failures": {c: {"participants_excluded": len(failed[c]), "of_which_failed_in_run0": int(sum(f["run0"] for f in failed[c])),
                                   "failed_fits_total": int(sum(f["failed_fits"] for f in failed[c])),
                                   "runs_with_failure_total": int(sum(f["runs_with_failure"] for f in failed[c]))} for c in ("A", "B")}}
    a, b = res["coded"]["A"], res["coded"]["B"]
    res["reading"] = a["as_if_no_path_reading"] if b["detected_as_control"] else "uninterpretable (injected control not detected)"
    return res


def _job(a):
    pid, paths, out = a
    runtime.be_nice()
    units.atomic_savez(units.unit_path(out, pid), **participant(pid, paths))
    return pid


def run_run(a) -> int:
    files = dreyer2023.enumerate_gdf(a.data)
    if not files:
        raise FileNotFoundError("no GDF files under the --data folder (expected 'DATA */*/*.gdf')")
    if a.eligible:
        ids = json.loads(Path(a.eligible).read_text(encoding="utf-8"))["eligible"]
    elif a.participants:
        ids = [int(x) for x in a.participants.split(",")]
    elif a.all_six_run_participants:
        ids = sorted(n for n, v in files.items() if all(r in v["runs"] for r in dreyer2023.RUNS))
        print(f"WARNING: {len(ids)} participants with six runs; the reported analysis used the 83 eligible participants "
              "(--eligible); this is not the reported cohort", flush=True)
    else:
        raise SystemExit("give --eligible (the reported cohort: 83 eligible participants), --participants, or "
                         "--all-six-run-participants (every participant with six runs: 86, not the reported cohort)")
    missing = [p for p in ids if p not in files or not all(r in files[p]["runs"] for r in dreyer2023.RUNS)]
    if missing:
        raise FileNotFoundError(f"participants without six runs under --data: {missing[:10]}")
    ids = ids[:a.limit or None]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, [files[p]["runs"][r] for r in dreyer2023.RUNS], str(out)) for p in ids
            if not units.complete(units.unit_path(out, p), ("A_pred", "B_pred", "flip"), PARAMS)]
    clock = runtime.Clock()
    with Pool(min(a.workers, max(1, len(jobs))), initializer=runtime.be_nice) as pool:
        for i, _ in enumerate(pool.imap_unordered(_job, jobs), 1):
            print(f"unit {i}/{len(jobs)} done", flush=True)
    units.atomic_json(out / f"RUN_RECEIPT_{int(time.time())}.json", {"workflow": "external-recipe-run", "units": len(jobs), "params": PARAMS, **clock.read()})
    return 0


def run_analyse(a) -> int:
    res = analyse(a.units)
    units.atomic_json(a.out, res)
    print(json.dumps({"A": res["coded"]["A"]["as_if_no_path_reading"], "B_detected": res["coded"]["B"]["detected_as_control"],
                      "reading": res["reading"]}))
    return 0


def add_parser(sub) -> None:
    fmt = argparse.RawDescriptionHelpFormatter
    p = sub.add_parser("external-recipe-run", help="MNE CSP+LDA example as an external recipe (CPU; needs mne)", description=__doc__, formatter_class=fmt)
    p.add_argument("--data", required=True, help="Dreyer2023 'BCI Database/Signals' folder")
    p.add_argument("--eligible", default=None, help="JSON written by 'eligibility' (the reported analysis used the eligible cohort)")
    p.add_argument("--participants", default="", help="comma list of participant numbers")
    p.add_argument("--all-six-run-participants", action="store_true",
                   help="every participant with six runs (86 in Dreyer2023; NOT the reported cohort of 83 eligible participants)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=run_run)
    p = sub.add_parser("external-recipe-analyse", help="analysis of the external-recipe units (cohort aggregates)", description=__doc__, formatter_class=fmt)
    p.add_argument("--units", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_analyse)
