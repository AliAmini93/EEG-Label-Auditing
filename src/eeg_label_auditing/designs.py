"""Fold assignment, label-assignment designs and their seeded random streams.

All streams are numpy Generators keyed by integer lists, so every draw is reproducible from (stream id,
participant, ...). Specification:
  * folds: within each stratum (recording run x class), a random permutation of the stratum's items dealt cyclically
    to 5 folds from a random start; stream [1801, participant, number of window offsets, 0 trial-unit / 1 window-unit];
    trial-unit pipelines assign folds to trials and windows inherit them;
  * independent Bernoulli flips ("bernoulli_v2"): refit 0 unmodified; per dose q an independent generator
    [1802, participant, round(100 q)] gives rows random((refits, N)) < q; doses 0.02 x 50, 0.05 x 20, 0.1 x 10,
    0.2 x 10, 0.5 x 4 (recovery analyses);
  * exact-count and low-dose variants: [1931, participant, round(10^4 q), 100], 0.0125 x 80, independent;
    [1933, participant, round(10^4 q), 100], exactly round(q n_c) trials of each true class per refit;
  * matched-refit audits: IRL rows of [1802, participant, 50] (its first rows are the q = 0.5 rows above);
    within-run permutations [2101, participant, j]; recomputed folds [2102, participant, j, n_offsets, unit];
    external-recipe flips [2103, participant, round(100 q)];
  * pilot design ("partition_v1"): every trial flipped exactly once per dose, balanced within recording run x class.
    It couples a unit's own flip to the flips of its peers and is kept only to reproduce the abandoned pilot.
"""

from __future__ import annotations

import numpy as np

N_FOLDS = 5
PIPELINE_OFFSETS = {"G500": ((0, 1, 2, 3, 4), "trial"), "W500": ((0, 1, 2, 3, 4), "window"),
                    "G1000": ((0, 2, 4), "trial"), "W1000": ((0, 2, 4), "window"),
                    "G2000": ((0, 4), "trial"), "N2000": ((0, 4), "window"),
                    "Sin": ((0, 1, 2, 3, 4), "trial"), "Sout": ((0, 1, 2, 3, 4), "trial")}
BERNOULLI_V2 = ((0.02, 50), (0.05, 20), (0.1, 10), (0.2, 10), (0.5, 4))


def deal_folds(strata: np.ndarray, rng: np.random.Generator, n_folds: int = N_FOLDS) -> np.ndarray:
    strata = np.asarray(strata)
    out = np.empty(strata.size, dtype=np.int64)
    for s in np.unique(strata):
        members = rng.permutation(np.flatnonzero(strata == s))
        start = rng.integers(n_folds)
        out[members] = (np.arange(members.size) + start) % n_folds
    return out


def folds(tag: str, y: np.ndarray, rec_run: np.ndarray, participant: int, labels: np.ndarray | None = None,
          stream: tuple | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(trial of each window, offset index of each window, fold of each window). `labels` replaces y in the strata
    (recomputed folds); `stream` replaces the default generator key."""
    offsets, unit = PIPELINE_OFFSETS[tag]
    n_t, n_o = len(y), len(offsets)
    trial = np.repeat(np.arange(n_t), n_o)
    off = np.tile(np.asarray(offsets), n_t)
    lab = np.asarray(y if labels is None else labels)
    strata_t = np.asarray(rec_run) * 2 + lab
    key = stream if stream is not None else (1801, int(participant), n_o, 0 if unit == "trial" else 1)
    rng = np.random.default_rng(list(key))
    fold = deal_folds(strata_t, rng)[trial] if unit == "trial" else deal_folds(strata_t[trial], rng)
    return trial, off, fold


def bernoulli_v2(n_units: int, participant: int, doses: dict | None = None) -> dict:
    """{q: (rows, n_units) bool} of the bernoulli_v2 scheme (rows nest when extended)."""
    out = {}
    for q, n in BERNOULLI_V2:
        k = n if doses is None else doses.get(q, 0)
        if k:
            out[q] = np.random.default_rng([1802, int(participant), int(round(q * 100))]).random((k, n_units)) < q
    return out


def stored_layout_flips(n_units: int, participant: int, runs: tuple) -> tuple[np.ndarray, np.ndarray]:
    """flip (1 + sum k, n_units) and dose for a refit selection, e.g. ((0.05, 20), (0.5, 4))."""
    d = bernoulli_v2(n_units, participant, dict(runs))
    flips, dose = [np.zeros(n_units, dtype=bool)], [0.0]
    for q, k in runs:
        flips.extend(d[q][:k])
        dose.extend([q] * k)
    return np.stack(flips), np.asarray(dose)


def f1_flips(n_units: int, participant: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([1931, int(participant), 125, 100])
    f = rng.random((80, n_units)) < 0.0125
    return np.vstack([np.zeros((1, n_units), dtype=bool), f]), np.asarray([0.0] + [0.0125] * 80)


def f3_flips(y: np.ndarray, participant: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y)
    flips, dose = [np.zeros(y.size, dtype=bool)], [0.0]
    for q, n in ((0.05, 20), (0.5, 4)):
        rng = np.random.default_rng([1933, int(participant), int(round(q * 10000)), 100])
        for _ in range(n):
            f = np.zeros(y.size, dtype=bool)
            for c in (0, 1):
                idx = np.flatnonzero(y == c)
                f[rng.choice(idx, size=int(round(q * idx.size)), replace=False)] = True
            flips.append(f)
        dose.extend([q] * n)
    return np.stack(flips), np.asarray(dose)


F4_STREAM, F4_DOSES, F4_MODES = 1935, ((0.05, 20), (0.5, 4)), ("bernoulli", "exact")


def f4_flips(y: np.ndarray, participant: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cancellation check (exploratory, predictions declared before the historical run): refit 0, then the doses
    0.05 x 20 and 0.5 x 4 with independent (Bernoulli) flips, then the same doses with exact-count flips (round(q n_c)
    trials of each true class, over the whole participant). Stream [1935, participant, round(1e4 q), mode index].
    Returns (flip, dose, mode) with mode -1 for refit 0, 0 Bernoulli, 1 exact count."""
    y = np.asarray(y)
    flips, dose, mode = [np.zeros(y.size, dtype=bool)], [0.0], [-1]
    for m, name in enumerate(F4_MODES):
        for q, n in F4_DOSES:
            rng = np.random.default_rng([F4_STREAM, int(participant), int(round(q * 10000)), m])
            if name == "bernoulli":
                flips.extend(rng.random((n, y.size)) < q)
            else:
                for _ in range(n):
                    f = np.zeros(y.size, dtype=bool)
                    for c in (0, 1):
                        idx = np.flatnonzero(y == c)
                        f[rng.choice(idx, size=int(round(q * idx.size)), replace=False)] = True
                    flips.append(f)
            dose.extend([q] * n)
            mode.extend([m] * n)
    return np.stack(flips), np.asarray(dose), np.asarray(mode, dtype=np.int8)


# ---------------------------------------------------------------------------------------- matched-refit streams
def irl_flips(n_units: int, participant: int, rows: int) -> np.ndarray:
    """Independent q = 0.5 rows; the q = 0.5 rows of bernoulli_v2 (4) are its first rows."""
    return np.random.default_rng([1802, int(participant), 50]).random((rows, n_units)) < 0.5


def perm_labels(y: np.ndarray, rec_run: np.ndarray, participant: int, j: int) -> np.ndarray:
    """Within-recording-run uniform permutation of the original labels (PERM-F run j, 1-based)."""
    y, rec_run = np.asarray(y), np.asarray(rec_run)
    rng = np.random.default_rng([2101, int(participant), int(j)])
    z = y.copy()
    for r in np.unique(rec_run):
        idx = np.flatnonzero(rec_run == r)
        z[idx] = y[idx][rng.permutation(idx.size)]
    return z


def perm_rf_folds(tag: str, z: np.ndarray, rec_run: np.ndarray, participant: int, j: int):
    """Folds recomputed by the same rule on (recording run x permuted label), stream [2102, p, j, n_o, unit]."""
    offsets, unit = PIPELINE_OFFSETS[tag]
    return folds(tag, z, rec_run, participant, labels=z,
                 stream=(2102, int(participant), int(j), len(offsets), 0 if unit == "trial" else 1))


def e3_flips(n_units: int, participant: int, q: float, rows: int) -> np.ndarray:
    return np.random.default_rng([2103, int(participant), int(round(q * 100))]).random((rows, n_units)) < q


# ------------------------------------------------------------------------- recovery-analysis refit layout and pilot
REFERENCE_OF = {"W500": "G500", "W1000": "G1000", "N2000": "G2000", "Sout": "Sin"}
SELECT_K = 20                                      # supervised feature selection (Sin / Sout): 20 of 210 features
SCHEMES = {
    "partition_v1": ((0.2, 5), (0.1, 10), (0.5, 2)),            # (dose q, partitions K); abandoned pilot design
    "bernoulli_v2": BERNOULLI_V2,                               # (dose q, independent refits)
}


def label_runs(y: np.ndarray, rec_run: np.ndarray, participant: int, scheme: str = "bernoulli_v2") -> dict:
    """Own-label refits of the recovery analyses: flip (n_refits, n_trials) bool and dose (n_refits,); refit 0 is the
    unmodified pipeline. 'partition_v1' reproduces the abandoned pilot (every trial flipped once per dose, balanced
    within recording run x class); 'bernoulli_v2' is the independent design used for every reported analysis."""
    y, rec_run = np.asarray(y), np.asarray(rec_run)
    flips, dose = [np.zeros(y.size, dtype=bool)], [0.0]
    for q, n in SCHEMES[scheme]:
        rng = np.random.default_rng([1802, int(participant), int(round(q * 100))])
        if scheme == "partition_v1":
            part = np.empty(y.size, dtype=np.int64)
            for s in np.unique(rec_run * 2 + y):
                idx = rng.permutation(np.flatnonzero(rec_run * 2 + y == s))
                if idx.size % n:
                    raise ValueError("stratum size not divisible by the number of partitions")
                part[idx] = np.arange(idx.size) % n
            flips.extend(part == k for k in range(n))
        else:
            flips.extend(rng.random((n, y.size)) < q)
        dose.extend([q] * n)
    return {"flip": np.stack(flips), "dose": np.asarray(dose)}


def assigned_labels(y: np.ndarray, flip: np.ndarray) -> np.ndarray:
    """(n_refits, n_trials) assigned labels in {0, 1}."""
    return np.where(flip, 1 - np.asarray(y)[None, :], np.asarray(y)[None, :]).astype(np.int8)


def stratified_folds(strata: np.ndarray, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Fold id per item (argument order of the segment-level and natural-copy runners); same draws as deal_folds."""
    return deal_folds(strata, rng, n_folds)


def select_refits(lr: dict, spec: str) -> np.ndarray:
    """Indices of the unmodified refit plus the first k refits of each requested dose, e.g. "0.05:10,0.5:2"."""
    keep = [0]
    for item in spec.split(","):
        q, k = item.split(":")
        idx = np.flatnonzero(np.isclose(lr["dose"], float(q)))
        if idx.size < int(k):
            raise ValueError(f"dose {q} has only {idx.size} refits in the scheme")
        keep.extend(idx[:int(k)].tolist())
    return np.asarray(keep, dtype=np.int64)
