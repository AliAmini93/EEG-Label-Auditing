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

## Additions and real-data parity on R24D-4B

The R24D-4B completion pass starts from the R24D-4 candidate commit `506292d318f0e3bd2c6452544c3a4b8900c5cb6c` against
the same frozen research evidence pin `3dc69ceadaa888796a9bec6cf981c3cfe8a7bd6d`. The full parity tables, gap register,
and privacy/sync receipts are kept with the private research record (`R24D4B`).

**Role and review disclosure:** This pass ran in Antigravity Orchestrator with Gemini 4 Neon / xhigh selected for both
Planner and Executor inside one unified session. All diff reviews are same-model, single-session reviews; no independent
or human code review and no independent scientific reproduction have taken place.

### Derivations

* **clean-room implementation (`data/hs_stroke.py`, `build-store --cohort hsstroke`):** implemented from the documented
  mathematical and format specification of the authors' separate private benchmark repository (pinned at commit
  `1d5b099de3102cb5aec857419725b4ad7217244e`, v0.2.0, which grants no project-wide reuse licence). Code was not copied
  verbatim; filtering and OAS shrinkage reuse `data/lee2019_historical.py`. Trial hashes and source subject identifiers
  are omitted from default outputs (`--write-private-hashes` writes hashes into `distinct.npz` with mode `0600`).
* **ported from archived analysis scripts:**
  * `workflows/integrity.py` (`integrity-raw`, `integrity-units`): local-only E4-0..E4-4 raw-file SHA-256 and
    duplicate-window screening (counts only in `--out`; optional `--private-digests` mode `0600`) and E4-8/9 unit-stream
    re-derivation with Dreyer2023 presets.
  * `workflows/pilot.py` (`pilot --full`): opt-in uncited exploratory blocks (`recovery`, `recovery_multi_dose`,
    `ranking`, `beta_by_dose`) matching the committed pilot-v2 analyser (`bcb7e56`). The default remains `cells`-only.
    The archived first-pilot JSON (`partition_v1`) was written by an earlier uncommitted revision lacking 183 keys
    (`shift_*_probit`, `score_mid`); those are never fabricated.
  * `workflows/deap_decomposition.py` (`deap-decompose-analyse`, `deap-loto-analyse`, `deap-decompose-run`,
    `deap-loto-run`): DEAP reference-dependence decomposition and leave-one-trial-out (LOTO) reference. Analysis commands
    keep the verbatim declared-rule reading strings of the original scripts.
  * `workflows/thinning.py` (`thinning-analyse`, `thinning-c2s`): exploratory thinning summaries and DEAP C2S
    stratified-thinning control and fold-coupling analyses (with draw-mask re-derivation).
  * `workflows/numerics_orchestration.py` (`numerics-rerun`, `numerics-gates`, `numerics-analyse`): v2 Option D+
    555-row planned job matrix, D/H gate evaluation, and 31-run realization comparison (dry-run default; blanket
    execution and `--plan matrix --execute` refused; `R0` is never replaced).
* **new / extended:**
  * `displays/inline_tables.json` and `verify-inline-tables`: traces 24 numeric/status entries in `tab:motivation`
    (19) and `tab:status` (5) to cohort-level JSONs and manuscript `.tex` sources without modifying the manuscript.
  * `make-displays --inputs-dir` / `--references-dir`: standalone execution without a full research archive checkout,
    multi-file missing-input reporting, `reference_copies` SHA-256 verification, fallback to `manifest.json` reference
    SHA-256 when archived output files are absent on disk, and separated receipt flags (`data_tables_ok`,
    `figure_bytes_ok`, `environment_font_ok`, `environment_matplotlib_matches_pin`).
  * `numerics.ENV_KEYS`: records both `PYTORCH_ALLOC_CONF` and legacy `PYTORCH_CUDA_ALLOC_CONF`.

### Real-data parity checks (private environment; fixed tolerances set before evaluation)

| Check | Data tier | Scope | Max diff / result |
|---|---|---|---|
| `G-01` RA-1 (`contrast-table` from `matched-analyse --sensitivity ra1`) | real units | 21 rows, 966 cells | `0.0` (0 mismatches) |
| `G-01` RA-3 (`waveform-weighting`) | real units (14 subj) | 200 main rows (2,000 cells), 44 materiality rows (352 cells), 7 grouping checks (14/14) | `0.0` (note: 1-word prose difference `"here"` in `kish_conditions` and 3 archived-only diagnostic keys in `RA3_summary.json`) |
| `G-01` RA-4 (`--a0-clip n0` + `compare-verdicts`) | real units | 9/10 studies (397 boolean leaves, 0 changed, `0.0 pp`) + `f2_dreyer2023_025` TSSVM (83 subj, 2 nonzero) | `delta_pp = +0.011237093925325` (`1.73e-18` vs archived; `err_nc` and `err_n0` exact `0.0`) |
| `G-01` RA-5 (`--census` + `matched-analyse --sensitivity census`) | real units | 974 E1 rows (18,506 cells) + 294 recovery rows (4,410 cells) + 16 F2 rows (176 cells) = 1,284/1,346 | `0.0` (0 mismatches; 62 `R19A_lee2019` rows unmounted) |
| `G-01` RA-6 (`matched-analyse --sensitivity parity-strata`) | real units | 72 rows, 1,296 cells (34 at `max_group=110`, 49 at `55`) | `0.0` (0 mismatches) |
| `G-02` E2 (`recovery --variant ARMS_C` + `decision-flags`) | real units | 9/10 studies: 98/98 recovery flags (8 changed: 6 met→not met, 2 not met→met) | `0.0` (0 mismatches; 30 flags / 1 changed in `R19A_lee2019` unmounted; 10-study archive recount 9/128 exact) |
| `G-03` R24D-1 v2 matrix, gates, R0 replay | archived + real units (83 subj) | 555-row matrix, `GATES.json` (55 leaves), 180 R0 rows in `D1_DETECTIONS.tsv` | exact (`0.0`, 0 mismatches, 0 role diffs); 1,660 rerun units unmounted |
| `G-04` F4 cancellation (`refits-lowdose --module F4` + `cancellation`) | full CPU rerun from real stores | Dreyer2023 (83 subj, 431 leaves) and Lee2019 (54 subj, 431 leaves) | `6.94e-18` (Dreyer2023, 4/8 Holm reduced, 8/8 detected) and `3.47e-18` (Lee2019, 0/8 reduced, 8/8 detected); `integrity-units` `f4` 1/1 each |
| `G-05` `pilot` (`cells` block) | real units (14 subj) | v1 (2,304 leaves) and v2 (3,840 leaves) | `1.11e-16` (0 mismatches) |
| `G-06` `neighbour-labels` | real units | 7/9 accessible dirs (4 + 12 + 12 = 28/32 cells) | `<= 1.39e-17` (2 Lee2019 network dirs unmounted) |
| `G-06` `blocked-reference` | full CPU rerun from real stores | Dreyer2023 (83 subj, 68 leaves) and Lee2019 (54 subj, 68 leaves) | `1.73e-18` and `1.11e-16` |
| `G-07` `build-store --cohort lee2019 --recipe historical` | raw-data rebuild (108 MATs, 54 subj) | `c3` (21,600 windows) and `c4` (129,600 windows) via `compare-stores` + bitwise check | bitwise exact (`T0` 100 %, `T1 = T2 = 0`, 7/7 meta exact) |
| `G-08` `label-sequence` | real unit labels (54 & 83 subj) | 4 lags × 2 cohorts | `0.0` for means, expected-shuffled, and 95 % *t*-intervals (*z*-intervals differ by `7.2e-5`–`1.35e-4`; original producer script never committed) |
| `G-09` R23E P1, P1b, P2, P3, P4, P5 | real units | P1 (27,905), P1b (157), P2 (232, 76 widened, 0 class changes), P3 (9/10 × 4 variants), P4 (9/10), P5 (145) | P1/P1b/P2/P3/P5 `0.0`; P4 `<= 4.55e-13` (`R19A_lee2019` unmounted) |
| `G-10` `deap-decompose-analyse` & `deap-loto-analyse` | real units (32 subj) | R20-X (404 leaves, 7 dirs) and R20-Y (114 leaves, 4 dirs) | `0.0` (0 mismatches) |
| `G-11` `thinning-analyse` & `thinning-c2s` | real units | 6 unit sets (1,508 leaves total + fold-stratified mask check) | `<= 1.11e-16` (0 mismatches) |
| `G-12` `build-store --cohort hsstroke` | raw-data rebuild (`v1`+`v3`, 278 sessions) | 14 subj, 57,902 instances, 23,382 distinct waveforms (`covs.npy`, `eeg.npy`, `instances.npz`, `distinct.npz`) | bitwise exact (`0` hashes/subject strings in default output) |
| `G-13` `integrity-raw` & `integrity-units` | raw GDFs (516) + real units | E4-0..E4-4 (86 subj / 498 eligible files, 0 digests in `--out`); E4-8/9 (7 Dreyer2023 stores, 84 leaves) | E4-1..E4-4 shared counts exact; E4-8/9 `0.0` (7/7 equal) |
| `G-14` `verify-inline-tables` | archived JSONs + `.tex` | `tab:motivation` (19) + `tab:status` (5) | 24/24 PASS |
| `G-15` `pilot --full` | real units (14 subj) | v2 (24,255 leaves); v1 shared keys (14,349 leaves) | `4.44e-16` (v2), `2.22e-16` (v1 shared; 183 port-only keys absent in uncommitted v1) |
| `label-free` | real `c3` store (54 subj) | 23 leaves, 864,000 recomputed predictions | `0.0` (0 changed predictions) |

### Unmounted subsets and packaging verification

* **Unmounted in the local verification sandbox:** `R19A_lee2019` (1 of 10 recovery studies, including 2 of 9
  neighbour-label directories), the 1,660 real-data rerun units of the R24D-1 v2 campaign, and raw DEAP
  (`data_preprocessed_python`, EULA-covered). Those subsets remain unverified directly in this pass.
* **Offline packaging:** Wheel (`eeg_label_auditing-0.1.0.dev0-py3-none-any.whl`) and source distribution built offline
  with `setuptools.build_meta` from a clean `git archive` export (no installation or dependency fetch). Extracted into
  scratch and verified via `PYTHONPATH`: imports, `importlib.resources` (4 JSON manifests + 14 generator scripts),
  `--version`, `--help` for all 44 commands, `synthetic-demo`, and standalone `make-displays --inputs-dir`
  (`--manuscript-readback --strict`, 41/41 verified against manifest SHA-256 with only 1 reference file on disk, 5/5
  structural, 53/53 PASS).


