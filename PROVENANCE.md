# Provenance

## Origin

The code was ported from the authors' private research code (not public) at research commit
`f35dfb0247ad0ee213c4f02f359469fbccf4a6bf`. The research history is not part of this repository. The authors keep
a file-level map with their private research record, together with the receipts of the mechanical ports. The map
gives, for each package file, its research source files, the SHA-256 of both, the derivation and the verification.

How modules were derived:

* **ported verbatim, except the changes listed below** (names, imports and docstrings neutralised): designs, scoring,
  stats, matched, recovery, spd, decoders, windowing, gdf, recipe_adapter, the matched-refit analysis and the
  label-free case;
* **adapted** (the runners of the original analyses, re-organised as commands; protocol constants unchanged): refits,
  matched arms, realistic cases, external recipe, data readers and stores;
* **new**: command line, unit I/O helpers, the synthetic demonstration and the tests.

## Changes with respect to the original analysis code

* Paired intervals: Newcombe method 10 is the default (`matched.paired(method=10)`; `matched-analyse
  --newcombe-method`). The original helper described itself as method 10 but computed method 8 (uncorrected phi).
  That arithmetic is kept as the labelled legacy option. On the 232 paired intervals of the reported comparison,
  method 10 widens 76 and changes no classification.
* Both network trainers are available: the final-epoch output of the first analysis and the per-epoch read-outs of the
  later ones (`refits-network --trainer final|readouts`).
* The network seed-agreement analysis now merges, per participant, all directories registered under one key. The
  original read only one directory per key.
* Output key names of the matched-refit analysis are kept, so that aggregates can be compared leaf by leaf. One
  descriptive title (`E1_P_primary_k10.label`) was reworded, and the S8 title now states its Holm family size.
* Input handling (no effect on any computed value): absent or empty unit folders and data folders are reported as
  missing inputs. Merging unit folders that hold different copies of the same prediction key is an error. Refit
  commands lock their parameters per output folder (`RUN_PARAMS.json`). `--refits` is validated against the flip
  scheme before any fitting. A network analysis without per-epoch read-outs omits the per-epoch tables instead of
  writing empty ones. `external-recipe-run` accepts the eligibility JSON (`--eligible`).

## Checks against the original code (run with AI assistance in the workflow that made the port; not independent)

The checks below were run in the authors' private research environment. They are **not reproducible from this
repository alone**: they import the original research code, and they read stored prediction units of the real
datasets. Their scripts and logs are kept with the private research record. The tests shipped in `tests/` are listed
separately.

| Check (private environment) | Scope | Result |
|---|---|---|
| Source-vs-port equivalence on synthetic inputs | designs, statistics, scoring, decisions, decoders, networks (CPU), recovery rules, segment and copies protocols, window recipe, matched analysis, external-recipe analysis, label-free case | 15 tests, all exact (bitwise) |
| Matched-refit analysis from the stored units, method 8 vs the stored first-analysis output | 27,905 leaves | all equal, except the one reworded title |
| Same, method 10 vs the corrected interval table | 232 intervals | limits equal (difference 0), Holm p and classes equal; 76 widened, 0 classes changed |
| Recovery analyses from the stored units vs the original module | 10 studies x 4 estimator variants | all leaves equal |
| Recovery analyses (reported variant) vs the stored historical aggregates | 10 studies, 11,407 leaves | within 1e-9 (largest difference 4.547e-13) |
| External-recipe analysis from the stored units vs the stored output | 145 leaves | all equal |

Shipped tests (`tests/`): unit tests of the statistics, designs, scoring and networks; regression pins for the 232
paired intervals; `--help` for every command; missing-input and parameter-lock behaviour; and synthetic end-to-end
chains (refits → recovery; refits → matched arms → matched-refit analysis; the synthetic demonstration in a path
with spaces). The fixture's intervals come from the research analysis, whose arithmetic this package ports. The tests
therefore pin the port to those values: a regression check, not an independent validation.

Not re-run with this package: the refit and fitting stages on real data (decoder and network training), the data
readers on the raw data, and the store builders. Network predictions are not expected to be bit-identical across
devices, library versions, kernels, TF32 settings or model groupings. With ten CPU threads, two members of one tiny
grouped network in `tests/test_network_invariance.py` (they differ only in labels outside the compared trial, or not
at all) differed by up to 2.5e-5 (EEGNet) and 6.7e-4 (ShallowConvNet) in score; with one thread the difference was 0.
That test compares members of one group; it does not compare a grouped fit with a one-at-a-time fit (`M = 1`). The
float64 comparison of grouped and one-at-a-time fits is `tests/test_numerics.py`.

## Additions on the R24D-4 synchronisation branch

The research evidence pin of these additions is commit `3dc69ceadaa888796a9bec6cf981c3cfe8a7bd6d`. The port receipts are
kept with the private research record (R24D4). All checks below were made with AI assistance in the same workflow
that wrote the code. They are not independent, and no human code review has taken place.

Derivations:

* **vendored** (archived generators of the manuscript's figures and tables; 14 scripts):
  `src/eeg_label_auditing/displays/generators/`. `VENDOR.json` records for each file its archive path and commit, its
  git blob, the SHA-256 of the vendored copy and the changes. Changes: git calls replaced by a recorded constant or a
  vendored reference file, and the interpreter path in usage text neutralised. Post-generation table edits made by
  hand in the archive are declared with their attribution in `displays/post_edits.json`.
* **re-implemented from the archived analysis scripts, then checked against their archived aggregates**:
  * RA-1: `contrasts.py`, `contrast-table`, `recheck-contrasts`;
  * RA-2: `interval_rules.py`, `interval-rules`;
  * RA-7: `ra.inventory`, `estar-inventory`;
  * the cross-variant decision flags: `decision-flags` (recount of the archived E2 aggregate; the ARMS_C side is
    tested on synthetic units only).
* **re-implemented from the archived analysis scripts, tested on synthetic units only** (their inputs are
  participant-level units): RA-3 to RA-6 (`ra.py`, `waveform-weighting`, `recovery --a0-clip/--census`,
  `matched-analyse --sensitivity`, `compare-verdicts`).
* **ported verbatim**: the execution-noise share (`numerics_probe.noise_share`) of the R24D-1 v2 aggregate analysis.
* **ported from the historical scripts, then checked against them on synthetic inputs only** (their real-data
  inputs are private units, stores or raw files):
  * `refits-lowdose --module F4` and `cancellation`: flips, per-participant values and cohort aggregation equal,
    to 1.4e-17;
  * `pilot`, the cited `cells` block: equal, difference 0 on both pilot schemes;
  * `neighbour-labels` and `blocked-reference`: equal, difference 0;
  * `build-store --cohort lee2019 --recipe historical` (`data/lee2019_historical.py`): all five arrays bitwise equal
    on synthetic MAT files;
  * `label-free --cohort`: output key only.
* **new**: numerical profiles and device choice (`numerics.py`); `numerics-probe` and `numerics-compare`;
  `make-displays`; input validation and exit codes.
* **re-derived, original producer not preserved**: `label-sequence` (the sequence-structure aggregate of the earlier
  label analysis had no committed producer). Its recipe follows the keys and the stated description of that aggregate;
  its parity with the aggregate on real labels has not been verified.

| Check (private environment; archived cohort-level aggregates only) | Result |
|---|---|
| `make-displays` against the archive at the pin, fresh font cache | 41 of 41 outputs byte-identical (18 figure files, 16 tables, 7 plotted-data files); structural checks 5 of 5; numerical readback of the manuscript 53 of 53 |
| RA-1 `recheck-contrasts` on the archived contrast table | 21 rows, 0 mismatches, largest difference 0 |
| RA-2 `interval-rules` on the archived aggregates | 68 of 68 cells equal to the archived sensitivity table |
| RA-7 `estar-inventory` on the archived inventory | 64 rows (58 distinct + 6 nested) identical; summary keys equal |
| `decision-flags` on the archived E2 aggregate and the 10 historical R aggregates | 9 changed decisions (7 met → not met, 2 not met → met) of 128, equal to the stored counts |

Changed behaviour of existing commands (none changes a reported number):

* New network training defaults to `--numerics deterministic_fp32` (proposed; owner decision pending).
  `--numerics historical` reproduces the archived library defaults.
* `--device auto` records its choice. An explicit `--device cuda` stops if CUDA is unavailable.
* `external-recipe-run` without `--eligible` or `--participants` stops (exit code 1) instead of using all 86
  participants with six runs.
* Warnings: the blanket warning suppression was replaced by narrow filters for known harmless warnings. Other
  warnings (for example SciPy precision messages on nearly identical values) are now shown.
* Resuming: a parameter record without `numerics` counts as `historical`. `matched-network` no longer retrains
  units written with other parameters silently; it stops, except for a different `--max-group`, which is recorded per
  unit.

Tested on synthetic units only: RA-3, RA-4, RA-5, RA-6, the ARMS_C side of `decision-flags`, `label-sequence`,
`numerics-compare`, and the ports listed above. Their real-data inputs are participant-level units, which this package does not include and these
checks did not read.

Numerical profiles: `historical` reproduces the library defaults of the archived network refits. The proposed default
for new training is `deterministic_fp32`, pending the owners' decision. On synthetic data on one machine (RTX 5090,
torch 2.9.1+cu128, cuDNN 91002), `numerics-probe` found:

* `deterministic_fp32`: bit-identical target slots and repeats on CPU and CUDA;
* `historical` on CUDA: repeats of ShallowConvNet that were not bit-identical.

This shows nothing about other devices, drivers, library versions or group sizes (docs/NUMERICS.md). Archived
network jobs were not run under a deterministic profile.

