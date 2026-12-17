"""numerics-probe and numerics-compare.

numerics-probe: does a change to the sibling models of a grouped network fit reach the target models' outputs?

SYNTHETIC data only (seeded Gaussian signals with a class gain; no recording). One fixed group layout of M models;
targets are every third slot (0, 3, 6, ...), siblings the others. Arms, each trained with the same seeds:
  A  baseline                     B  one training label of sibling 1 flipped
  C  siblings trained on other labels (independent draws)
  D  siblings read a scaled, permuted appended copy of the inputs
  N  siblings read an unchanged appended copy of the inputs (index change only)
For every arm and target: are the final scores and the per-epoch predictions bit-identical to arm A, and the maximum
absolute score difference. A repeat of arm A checks run-to-run identity at the fixed shape. --positive-control LAM adds
a model with a planted cross-slot path (logits + LAM x group mean), which the same comparison must detect.

The answer holds for this machine, library versions, profile, device, layout and synthetic data only. It is not a
proof of a mechanism, says nothing about other group sizes (group shape can change the numerical path), and is not a
statement about archived jobs. --numerics historical reproduces the archived library defaults (non-deterministic
algorithms allowed); deterministic_fp32 is the proposed default for new training.

numerics-compare: two executions of the same network refits (for example refits-network or matched-network run twice,
or under two profiles, into two output folders): per prediction key, the share of identical held-out predictions and
the execution-noise share of the per-refit accuracy (noise_share: rho, rho_mean and their maximum with a participant
bootstrap, as in the R24D-1 v2 diagnostic). Reads participant-level units; writes cohort aggregates only.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .. import numerics, units


def synthetic(n: int, C: int, T: int, gain: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    x = rng.standard_normal((n, C, T))
    x[y == 1, 0] *= 1.0 + gain
    return y, x.astype(np.float32)


def layout(n: int, M: int, blocks: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Model m tests block m % blocks and trains on the other rows."""
    b = np.array_split(np.arange(n), blocks)
    test = np.stack([b[m % blocks] for m in range(M)])
    rows = np.stack([np.setdiff1d(np.arange(n), b[m % blocks]) for m in range(M)])
    return rows, test


def arm_inputs(y: np.ndarray, x: np.ndarray, M: int, seed: int) -> tuple[dict, list[int], list[int]]:
    n = y.size
    rows, test = layout(n, M)
    lab = np.tile(y, (M, 1)).astype(np.int64)
    tg = list(range(0, M, 3))
    sib = [m for m in range(M) if m not in tg]
    out = {"A": (x, lab, rows, test)}
    b = lab.copy()
    b[sib[0], rows[sib[0], 0]] = 1 - b[sib[0], rows[sib[0], 0]]
    out["B"] = (x, b, rows, test)
    c = lab.copy()
    rng = np.random.default_rng(seed + 1)
    for s in sib:
        c[s] = rng.integers(0, 2, n)
    out["C"] = (x, c, rows, test)
    for arm, alt in (("D", (2.5 * x[np.random.default_rng(seed + 2).permutation(n)]).astype(x.dtype)), ("N", x.copy())):
        xd, ld = np.concatenate([x, alt]), np.concatenate([lab, lab], axis=1)
        rd, td = rows.copy(), test.copy()
        rd[sib], td[sib] = rd[sib] + n, td[sib] + n
        out[arm] = (xd, ld, rd, td)
    return out, tg, sib


def planted(base):
    class Planted(base):
        """POSITIVE CONTROL ONLY: each slot's logits receive LAM x the mean logits of the group (a cross-slot path)."""
        LAM = 0.0

        def forward(self, x, masks=None, pair_of=None):
            out = super().forward(x, masks, pair_of)
            return out + self.LAM * out.mean(dim=1, keepdim=True)
    return Planted


def run(a) -> int:
    torch, dev, rec = numerics.setup(a)
    from .. import networks
    y, x = synthetic(a.trials, a.channels, a.samples, a.gain, a.seed)
    A, tg, sib = arm_inputs(y, x, a.group_size, a.seed)

    def fit(cls, arm):
        xx, lab, rows, test = A[arm]
        out = networks.train_group_readouts(cls, torch.as_tensor(xx, device=dev), torch.as_tensor(lab, device=dev), rows, test,
                                            a.seed, dev, a.epochs, (a.epochs,))
        return out["score"][-1], out["pred_ep"]

    rows = []
    models = [(n, networks.MODELS[n], 0.0) for n in a.networks]
    if a.positive_control:
        models.append(("Shallow+planted", planted(networks.MODELS["Shallow"]), a.positive_control))
    for name, cls, lam in models:
        if lam:
            cls.LAM = lam
        sa, pa = fit(cls, "A")
        for arm in ["A (repeat)"] + list(a.arms):
            sx, px = fit(cls, "A" if arm == "A (repeat)" else arm)
            for t in tg:
                rows.append({"network": name, "planted_lambda": lam, "arm": arm, "target_slot": t,
                             "scores_bit_identical": bool(np.array_equal(sa[t], sx[t])),
                             "predictions_bit_identical": bool(np.array_equal(pa[:, t], px[:, t])),
                             "max_abs_score_difference": float(np.abs(sa[t] - sx[t]).max())})
            if arm == "B":
                rows.append({"network": name, "planted_lambda": lam, "arm": "B", "target_slot": f"sibling {sib[0]} (intervention check)",
                             "scores_bit_identical": bool(np.array_equal(sa[sib[0]], sx[sib[0]])),
                             "predictions_bit_identical": bool(np.array_equal(pa[:, sib[0]], px[:, sib[0]])),
                             "max_abs_score_difference": float(np.abs(sa[sib[0]] - sx[sib[0]]).max())})
    jobs = [(m, 0) for m in range(a.group_size)]
    rec["group_layouts"] = {"probe": numerics.group_layout(jobs, a.group_size)}
    tgt = [r for r in rows if isinstance(r["target_slot"], int) and r["planted_lambda"] == 0.0]
    summary = {"label": "SYNTHETIC numerical probe; valid for this machine, profile, device, layout and data only",
               "group_size": a.group_size, "targets": tg, "siblings": sib, "arms": list(a.arms), "epochs": a.epochs,
               "all_targets_bit_identical": all(r["scores_bit_identical"] and r["predictions_bit_identical"] for r in tgt),
               "repeat_bit_identical": all(r["scores_bit_identical"] for r in tgt if r["arm"] == "A (repeat)"),
               "interventions_reached_sibling": all(not r["scores_bit_identical"] for r in rows if str(r["target_slot"]).startswith("sibling")
                                                    and r["planted_lambda"] == 0.0)}
    if a.positive_control:
        pc = [r for r in rows if r["planted_lambda"] and isinstance(r["target_slot"], int) and r["arm"] in ("B", "C", "D")]
        summary["positive_control_detected"] = any(not r["scores_bit_identical"] for r in pc)
        reps = [r for r in rows if r["arm"] == "A (repeat)"]
        summary["positive_control_interpretable"] = all(r["scores_bit_identical"] for r in reps)   # not if repeats already differ
    units.atomic_tsv(f"{a.out}/PROBE_RESULTS.tsv", rows, ("SYNTHETIC data; targets compared with arm A bit for bit",))
    units.atomic_json(f"{a.out}/PROBE_RECEIPT.json", {"summary": summary, **rec})
    print(f"targets bit-identical to A: {summary['all_targets_bit_identical']}; repeat identical: {summary['repeat_bit_identical']}"
          + (f"; positive control detected: {summary['positive_control_detected']}" if a.positive_control else ""))
    return 0 if not a.expect_identical or (summary["all_targets_bit_identical"] and summary.get("positive_control_detected", True)) else 6


def noise_share(A: np.ndarray, B: np.ndarray, n_boot: int = 10_000, seed: int = 71213_06) -> dict:
    """Execution noise of a per-refit statistic relative to its spread over refits; A, B (participants, refits) are two
    executions. rho: noise variance of one execution = mean squared difference / 2 over the refit variance (mean
    within-participant variance); rho_mean: the same from the difference of participant means times the number of refits
    (larger if refits trained together share their noise); rho_gate = max. Port of the R24D-1 v2 statistic."""
    dv = np.nanmean((A - B) ** 2, axis=1) / 2
    rv = (np.nanvar(A, axis=1, ddof=1) + np.nanvar(B, axis=1, ddof=1)) / 2
    idx = np.random.default_rng(seed).integers(0, dv.size, size=(n_boot, dv.size))
    mv = A.shape[1] * (np.nanmean(A, axis=1) - np.nanmean(B, axis=1)) ** 2 / 2
    r = lambda v, i: np.sqrt(v[i].mean(-1) / rv[i].mean(-1))                                                       # noqa: E731
    b, every = np.maximum(r(dv, idx), r(mv, idx)), np.arange(dv.size)
    rho, rho_mean = float(r(dv, every)), float(r(mv, every))
    return {"participants": int(dv.size), "refits": int(A.size), "noise_sd": float(np.sqrt(dv.mean())), "refit_sd": float(np.sqrt(rv.mean())),
            "rho": rho, "rho_mean": rho_mean, "rho_gate": max(rho, rho_mean), "rho_gate_boot_lo": float(np.percentile(b, 2.5)),
            "rho_gate_boot_hi": float(np.percentile(b, 97.5)), "share_of_refits_changed": float((np.abs(A - B) > 0).mean())}


def run_compare(a) -> int:
    from .. import recovery as es
    left, right = dict(es.iter_units(a.a, check="design")), dict(es.iter_units(a.b, check="design"))
    pids = sorted(set(left) & set(right))
    if not pids:
        raise SystemExit("no participant in both unit sets")
    keys = sorted(k for k in left[pids[0]] if k.endswith("__pred") and all(k in left[p] and k in right[p] for p in pids))
    rows = []
    for k in keys:
        tag = k.split("__")[0]
        same = size = 0
        accA, accB = [], []
        for p in pids:
            ua, ub = left[p], right[p]
            pa, pb = ua[k], ub[k]
            if pa.shape != pb.shape:
                raise SystemExit(f"{k}: shapes differ for one participant ({pa.shape} vs {pb.shape})")
            same += int((pa == pb).sum())
            size += int(pa.size)
            y = ua["y"].astype(np.int64)
            yr = y[ua[f"{tag}__trial"].astype(np.int64)] if f"{tag}__trial" in ua else y
            accA.append((pa == yr[None, :]).mean(axis=1))
            accB.append((pb == yr[None, :]).mean(axis=1))
        A, B = np.stack(accA)[:, 1:], np.stack(accB)[:, 1:]                       # refits only (row 0 is the unmodified fit)
        rows.append({"key": k, "participants": len(pids), "predictions_identical": same, "predictions_total": size,
                     "agreement": same / size, **{f"accuracy_{x}": v for x, v in noise_share(A, B).items()}})
    units.atomic_tsv(f"{a.out}/NUMERICS_COMPARE.tsv", rows, ("two executions of the same refits; per-refit accuracy noise share",))
    print(f"{len(keys)} prediction keys over {len(pids)} participants; min agreement {min(r['agreement'] for r in rows):.5f}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("numerics-compare", help="two executions of the same network refits: agreement and noise share (aggregates)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", nargs="+", required=True, metavar="DIR", help="unit directories of execution A")
    p.add_argument("--b", nargs="+", required=True, metavar="DIR", help="unit directories of execution B")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_compare)
    p = sub.add_parser("numerics-probe", help="SYNTHETIC probe: do sibling interventions in a grouped fit reach target models?",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", nargs="+", choices=("EEGNet", "Shallow"), default=["EEGNet", "Shallow"])
    p.add_argument("--group-size", type=int, default=7, help="models in the one group (targets: every third slot)")
    p.add_argument("--arms", nargs="+", choices=("B", "C", "D", "N"), default=["B", "C", "D", "N"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--trials", type=int, default=60)
    p.add_argument("--channels", type=int, default=4)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--gain", type=float, default=0.6, help="class gain of channel 0 in the synthetic data")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--positive-control", type=float, default=0.0, metavar="LAM", help="also run a planted cross-slot model (e.g. 1e-3)")
    p.add_argument("--expect-identical", action="store_true", help="exit 6 unless every target is bit-identical (and the control detected)")
    numerics.add_arguments(p)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run)


if __name__ == "__main__":                                   # pragma: no cover
    sys.exit("use: python -m eeg_label_auditing numerics-probe --help")
