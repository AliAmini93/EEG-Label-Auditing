"""The 232 paired contrasts of the reported comparison: method 10 is the default, method 8 reproduces the first
(unpublished) analysis, and the correction changes intervals (76 of 232) but no classification (exact Holm p values and guards from the fixture)."""

import csv
from pathlib import Path

import pytest

from eeg_label_auditing import matched, newcombe

FIX = Path(__file__).resolve().parent / "fixtures" / "paired_contrasts_232.tsv"
ROWS = list(csv.DictReader((ln for ln in open(FIX, encoding="utf-8") if not ln.startswith("#")), delimiter="\t"))


def counts(r):
    return int(r["both"]), int(r["A_only"]), int(r["B_only"]), int(r["neither"])


def test_fixture_size():
    assert len(ROWS) == 232
    assert all(sum(counts(r)) == int(r["n"]) for r in ROWS)


@pytest.mark.parametrize("method,lo,hi", [(10, "m10_v1_lo_A_minus_B", "m10_v1_hi_A_minus_B"),
                                          (8, "legacy_m8_lo_A_minus_B", "legacy_m8_hi_A_minus_B")])
def test_intervals_reproduced(method, lo, hi):
    worst = 0.0
    for r in ROWS:
        x = newcombe.interval(*counts(r), method=method)
        worst = max(worst, abs(x["lo"] - float(r[lo])), abs(x["hi"] - float(r[hi])))
    assert worst <= 1e-15


def test_default_is_method10():
    r = ROWS[0]
    assert matched.paired([True] * 1 + [False], [True, True])["newcombe_method"] == 10          # default, no argument
    from eeg_label_auditing import cli
    a = cli.parser().parse_args(["matched-analyse", "--refits", "r", "--matched", "m", "--out", "o.json"])
    assert a.newcombe_method == 10
    assert newcombe.interval(*counts(r)) == newcombe.interval(*counts(r), method=10)


def test_76_changed_0_classification_changes():
    changed = class_changed = 0
    for r in ROWS:
        m8, m10 = newcombe.interval(*counts(r), method=8), newcombe.interval(*counts(r), method=10)
        changed += (m8["lo"], m8["hi"]) != (m10["lo"], m10["hi"])
        ga, gb = {"failed": r["guard_A_failed"] == "True"}, {"failed": r["guard_B_failed"] == "True"}
        c8 = matched.classify({"diff": m8["diff"], "newcombe95": [m8["lo"], m8["hi"]]}, float(r["holm_p"]), ga, gb)
        c10 = matched.classify({"diff": m10["diff"], "newcombe95": [m10["lo"], m10["hi"]]}, float(r["holm_p"]), ga, gb)
        assert c10 == r["classification_m10_v1"]
        assert c8 == r["classification_legacy_recomputed"]
        class_changed += c8 != c10
    assert changed == sum(r["interval_changed"] == "True" for r in ROWS) == 76
    assert class_changed == 0
