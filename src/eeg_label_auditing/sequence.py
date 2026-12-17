"""Label-sequence structure of the true labels in acquisition order (re-derivation of an archived aggregate).

For each participant and lag k: the share of pairs (i, i + k) within one recording run whose true labels are equal.
Cohort summary: mean over participants with a 95 % t interval (stats.mean_ci), and the share expected if the labels of
each run were shuffled without replacement, n_0 (n_0 - 1) + n_1 (n_1 - 1) over n (n - 1) per run, averaged with the
pair counts of lag 1 as weights ((n/2 - 1)/(n - 1) for balanced runs of n trials).

Status: RE-DERIVED. The producer of the archived R19_H_label_sequence_structure.json was never committed; this recipe
follows its keys and its stated description (same-label share at lag 1-4, expected value if shuffled). Agreement with
that aggregate on real labels has NOT been verified (it needs the private label sequences); the interval type of the
archived file is undetermined (its interval objects carry no n or sd), so lo/hi may differ even when the means agree.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from .stats import mean_ci


def participant_shares(y: np.ndarray, run: np.ndarray, lags=(1, 2, 3, 4)) -> dict:
    """Same-label share at each lag, pooled over the runs of one participant (pairs never cross a run boundary)."""
    y, run = np.asarray(y), np.asarray(run)
    out = {}
    for k in lags:
        same = pairs = 0
        for r in np.unique(run):
            yr = y[run == r]
            if yr.size > k:
                same += int((yr[k:] == yr[:-k]).sum())
                pairs += yr.size - k
        out[k] = same / pairs if pairs else float("nan")
    return out


def expected_shuffled(y: np.ndarray, run: np.ndarray) -> Fraction:
    """Pair-weighted (lag 1) expected same-label share if each run were shuffled without replacement (exact)."""
    num, den = Fraction(0), 0
    for r in np.unique(run):
        yr = np.asarray(y)[np.asarray(run) == r]
        n = yr.size
        if n < 2:
            continue
        n1 = int(yr.sum())
        n0 = n - n1
        e = Fraction(n0 * (n0 - 1) + n1 * (n1 - 1), n * (n - 1))
        num += e * (n - 1)
        den += n - 1
    return num / den if den else Fraction(0)


def cohort(sequences: list[tuple[np.ndarray, np.ndarray]], lags=(1, 2, 3, 4)) -> dict:
    """sequences: (labels, run index) per participant, in acquisition order."""
    per = [participant_shares(y, r, lags) for y, r in sequences]
    out = {f"share_same_label_at_lag{k}": mean_ci([p[k] for p in per]) for k in lags}
    exp = [expected_shuffled(y, r) for y, r in sequences]
    out["expected_if_shuffled_without_replacement"] = float(sum(exp, Fraction(0)) / len(exp))
    out["participants"] = len(sequences)
    out["status"] = "re-derived; original producer not preserved; real-data parity not verified"
    return out
