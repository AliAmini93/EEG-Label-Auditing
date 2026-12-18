# Provenance

## Origin

The code was ported from the authors' private research repository (not public). The research history is not part of this
repository; file-level port maps and detailed parity/privacy receipts are kept privately with the research record.

Pinned reference commits used during porting and verification:

* **Initial port baseline:** `f35dfb0247ad0ee213c4f02f359469fbccf4a6bf`
* **Frozen scientific evidence and display-generator pin:** `3dc69ceadaa888796a9bec6cf981c3cfe8a7bd6d`
* **HS-Stroke specification reference:** `PMIS-EEG` at commit `1d5b099de3102cb5aec857419725b4ad7217244e` (`v0.2.0`,
  separate repository granting no project-wide reuse licence; see below)

## Derivations

* **Ported verbatim (names, imports, and docstrings neutralised):** `designs`, `scoring`, `stats`, `matched`,
  `recovery`, `spd`, `decoders`, `windowing`, `gdf`, `recipe_adapter`, `matched_analyse`, `label_free`, and the
  execution-noise share (`numerics_probe.noise_share`).
* **Adapted runners (protocol constants unchanged):** `refits` (including F4 cancellation), `matched_classical`,
  `matched_network`, `segment_copies`, `external_recipe`, `data/` readers and stores (including
  `data/lee2019_historical.py`), `pilot` (default `cells` plus opt-in `--full` matching the committed v2 analyser),
  `neighbour` (`neighbour-labels`, `blocked-reference`), `integrity` (`integrity-raw`, `integrity-units`),
  `deap_decomposition`, `thinning`, and `numerics_orchestration`.
* **Re-implemented from the archived analysis scripts:** post-outcome sensitivity analyses (`contrasts.py`,
  `interval_rules.py`, `ra.py`, and `workflows/sensitivity.py`).
* **Clean-room implementation (`data/hs_stroke.py`, `build-store --cohort hsstroke`):** implemented from the documented
  mathematical and format specification of `PMIS-EEG` (`1d5b099de3102cb5aec857419725b4ad7217244e`). Code was not copied
  verbatim; filtering and OAS shrinkage reuse `data/lee2019_historical.py`. Trial waveform hashes and source subject
  identifiers are omitted from default outputs (`--write-private-hashes` stores hashes inside `distinct.npz` with mode
  `0600`).
* **Vendored display generators (`src/eeg_label_auditing/displays/generators/`, 14 scripts):** copied from the authors'
  archived scripts at `3dc69ceadaa888796a9bec6cf981c3cfe8a7bd6d` (`VENDOR.json` records each archive path, git blob,
  SHA-256, and port edit: replacing local interpreter paths and git calls). Hand edits applied to generated tables in
  the archive are declared in `displays/post_edits.json`.
* **Re-derived (original producer not preserved):** `label-sequence`. The archived sequence-structure aggregate had no
  committed producer script. The re-derived recipe matches the archived aggregate on real Lee2019 and Dreyer2023 labels
  to `0.0` for means, expected-shuffled values, and 95 % *t*-intervals (*z*-intervals differ by `7.2e-5`–`1.35e-4`), but
  exact provenance to the original script cannot be claimed.
* **New:** CLI, unit I/O helpers, numerical profiles (`numerics.py`), `numerics-probe`, `numerics-compare`,
  `compare-stores`, `make-displays` (`--archive`, `--inputs-dir`, `--references-dir`, separated receipt flags),
  `verify-inline-tables` (`displays/inline_tables.json`), `synthetic-demo`, input validation, exit codes, and `tests/`.

## Behavioural changes relative to the initial research code

None of these changes alters a reported study number:

* **Paired intervals:** Newcombe (1998) method 10 is the default (`matched.paired(method=10)`, `matched-analyse
  --newcombe-method 10`). The original helper was labelled method 10 but computed method 8 (uncorrected phi); method 8
  is retained as a labelled legacy option (`--newcombe-method 8`). On the 232 paired intervals of the reported
  comparison, method 10 widens 76 intervals and changes no classification.
* **Numerical profiles and device choice:** New network training defaults to `--numerics deterministic_fp32` (proposed
  default pending final author confirmation). `--numerics historical` reproduces the non-deterministic library defaults
  of the archived network jobs. `--device auto` records its choice; an explicit `--device cuda` stops (exit 4) if CUDA
  is unavailable. Both `PYTORCH_ALLOC_CONF` and legacy `PYTORCH_CUDA_ALLOC_CONF` are recorded in receipts.
* **Network trainers and merging:** Both trainers (`--trainer final|readouts`) are supported. Seed-agreement analysis
  merges all directories registered under one key per participant. A network analysis without per-epoch read-outs omits
  per-epoch tables instead of writing empty ones.
* **Input guards and resuming:** Missing/empty inputs exit 3. Merging directories with conflicting copies of the same
  prediction key fails. Refit commands record parameters in `RUN_PARAMS.json` and refuse to mix parameters (a legacy
  record without `numerics` counts as `historical`; `matched-network` permits differing `--max-group` and records it per
  unit). `external-recipe-run` requires `--eligible` or `--participants`. `numerics-rerun` defaults to dry-run and
  refuses blanket execution and `--plan matrix --execute`.
* **Pilot schema:** The archived first-pilot JSON (`partition_v1`) was written by an earlier uncommitted revision
  lacking 183 keys (`shift_*_probit`, `score_mid`) present in the committed v2 analyser; `pilot --full` never fabricates
  missing legacy keys, and the default remains `cells`-only.
* **Titles and warnings:** Output key names of `matched-analyse` are preserved; `E1_P_primary_k10.label` and the S8
  title were clarified. Blanket warning suppression was replaced by narrow filters for known harmless warnings.

## Verification scope and review disclosure

**Review disclosure:** The checks and diff reviews during porting and release preparation were performed by the authors
with AI assistance using identical model and effort settings for planning and execution in a single unified session.
They are **not** an independent or human code review, and **no** independent scientific reproduction has taken place.

All checks below ran in the authors' private environment using the fixed project interpreter (Python `3.11.15`, NumPy
`1.26.4`, SciPy `1.16.0`, scikit-learn `1.6.1`, PyTorch `2.9.1+cu128`, MNE `1.11.0`, matplotlib `3.10.7`, pytest
`9.1.1`; CUDA `12.8`, cuDNN `91002`, RTX 5090). Pre-specified tolerances were held fixed and never widened.

### Private source-vs-port and real-data parity checks

These checks read private saved prediction units, raw datasets, and/or archived cohort-level aggregates and are not
reproducible from this repository alone without those inputs:

| Check | Data tier | Scope | Result / max abs diff |
|---|---|---|---|
| Source-vs-port equivalence | synthetic | 15 module tests (designs, stats, scoring, decisions, decoders, CPU networks, recovery, segment/copies, windowing, analyses) | 15/15 PASS (bitwise exact) |
| Raw rebuild: Lee2019 historical (`c3`/`c4`) | raw MAT (108 files, 54 subj) | `c3` (21,600 windows) and `c4` (129,600 windows) | bitwise exact (`T0` 100 %, 7/7 meta arrays exact) |
| Raw rebuild: HS-Stroke (`v1`+`v3`) | raw MAT (278 sessions, 14 subj) | 57,902 instances, 23,382 distinct waveforms (`covs.npy`, `eeg.npy`, `instances.npz`, `distinct.npz`) | bitwise exact; 0 hashes/subject strings in default output |
| Integrity (`integrity-raw`, `integrity-units`) | raw GDF (516 files, 86 subj) + units | E4-0..E4-4 (498 eligible, 0 digests in `--out`); E4-8/9 (7 Dreyer2023 stores, 84 leaves + 2 F4 stores) | exact (`0.0`) |
| Full CPU reruns: F4 cancellation | real stores | Dreyer2023 (83 subj, 431 leaves) & Lee2019 (54 subj, 431 leaves) | `6.94e-18` (Dreyer), `3.47e-18` (Lee) |
| Full CPU reruns: blocked reference | real stores | Dreyer2023 (83 subj, 68 leaves) & Lee2019 (54 subj, 68 leaves) | `1.73e-18` (Dreyer), `1.11e-16` (Lee) |
| Full CPU rerun: label-free | real `c3` store (54 subj) | 23 leaves, 864,000 recomputed predictions | exact (`0.0`, 0 changed predictions) |
| Matched-refit (`matched-analyse`) | real units (83 subj) | P1 method 8 (27,905 leaves), P1b parity gates (157 leaves), P2 method 10 (232 intervals) | exact (`0.0`; 76 widened, 0 class changes; excl. 1 reworded `.label`) |
| Recovery studies (`recovery`, 4 variants) | real units (**10/10** studies) | P3 vs original module (45,668 leaves incl. 7,336 `R19A_lee2019`); P4 variant `R` vs historical aggregates (11,407 leaves incl. 1,832 `R19A_lee2019`) | P3 exact (`0.0`); P4 `<= 4.55e-13` (`R19A_lee2019`: `1.11e-16`) |
| External recipe (`external-recipe-analyse`) | real units (83 subj) | P5 (145 leaves) | exact (`0.0`) |
| RA-1 (`contrast-table`) | real units (83 subj) | 21 rows (966 cells) | exact (`0.0`) |
| RA-2 (`interval-rules`) | archived aggregates | 68/68 cells | exact (`0.0`) |
| RA-3 (`waveform-weighting`) | real units (14 subj) | 200 main rows (2,000 cells), 44 materiality rows (352 cells), 7 grouping checks (14/14), `RA3_summary.json` (120 leaves) | exact (`0.0`, incl. variance-ratio min/max `0.626`–`2.152`) |
| RA-4 (`--a0-clip n0`, `compare-verdicts`) | real units (**10/10** studies + F2) | 9 studies (397 bools) + `R19A_lee2019` (30 archive rows / 212 bools incl. subsets) + `f2_dreyer2023_025` TSSVM (`+0.011237 pp`) | 10/10 studies exact (`0.0`, 0 changed); F2 cell `1.73e-18` |
| RA-5 (`--census`) | real units (**all** studies + F2) | 974 E1 + 356 recovery (incl. 62 `R19A_lee2019`) + 16 F2 = **1,346/1,346** rows | exact (`0.0`) |
| RA-6 (`--sensitivity parity-strata`) | real units (83 subj) | 72 rows (1,296 cells; 34 at `max_group=110`, 49 at `55`) | exact (`0.0`) |
| RA-7 (`estar-inventory`) | archived inventory | 64 rows (58 distinct + 6 nested) | exact |
| E2 (`--variant ARMS_C`, `decision-flags`) | real units (**10/10** studies) | **128/128** recovery flags (98 across 9 studies + 30 `R19A_lee2019`) | exact (`0.0`; 9 changed: 7 met→not met, 2 not met→met) |
| Neighbour labels (`neighbour-labels`) | real units (**9/9** dirs) | **32/32** cells (1,184 leaves: Dreyer 4 net + 12 classical; Lee2019 16 incl. `n1_pilot`, `n1_confirmatory`) | `<= 1.39e-17` |
| Label sequence (`label-sequence`) | real unit labels (54 & 83 subj) | 4 lags × 2 cohorts (re-derived) | `0.0` (means, expected, 95 % *t*-CI) |
| Pilot (`pilot`, `pilot --full`) | real units (14 subj) | `cells`: v1 (2,304) & v2 (3,840); `--full`: v2 (24,255), v1 shared (14,349) | `<= 1.11e-16` (`cells`), `<= 4.44e-16` (`--full`) |
| DEAP decomposition & LOTO (analyses) | real units (32 subj) | R20-X (404 leaves, 7 dirs) & R20-Y (114 leaves, 4 dirs) | exact (`0.0`) |
| Thinning & C2S (`thinning-analyse`, `thinning-c2s`) | real units (**8/8** unit sets) | C2S control/fold-coupling + 6 thinning sets (incl. `R19_G_lee2019` 633 leaves & `R19_G_deap_networks_stratified` 146 leaves) = 2,287 leaves | `<= 1.11e-16` (fold-stratified masks bitwise) |
| Numerical orchestration (D+) | archived + real `R0` units | 555-row matrix, `GATES.json` (55 leaves), `R0` replay (180 rows in `D1_DETECTIONS.tsv`) | exact (`0.0`) |
| Manuscript displays & readback | external pinned archive | `make-displays --manuscript-readback --strict` (41 outputs, 5 structural, 53 readback) + `verify-inline-tables` (24 checks) | 41/41 byte-equal, 5/5, 53/53 PASS, 24/24 PASS |

### Not directly replayed on real data

* **Blanket historical GPU training:** Historical neural refits (and the ~50-hour numerical-diagnostic campaign) were not
  re-run in blanket form. Legacy GPU runs did not enable determinism flags and are not expected to be bit-reproducible.
* **1,660 saved numerical-diagnostic rerun units:** Located outside the local verification environment; only `R0` replay
  (180 rows), the 555-row matrix, and `GATES.json` were verified against saved real/archived files.
* **Raw DEAP (`data_preprocessed_python`, EULA):** Located outside the local verification environment. All three DEAP
  training commands (`refits-deap`, `deap-decompose-run`, `deap-loto-run`) were verified end to end on synthetic `.dat`
  inputs (including CUDA with `deterministic_fp32`), and all DEAP analysis commands were verified on the 32 real saved
  participant units above.

### Standalone clean-checkout, test, and packaging checks

Executed from a clean `git archive` export with no private research repository on `sys.path`:

* `pytest -q tests` on CPU: 323 passed, 1 skipped (the opt-in `ELPA_ARCHIVE_ROOT` display regeneration test, which passes
  when pointed at the pinned archive: 11 passed in `tests/test_displays.py`).
* Offline wheel (`py3-none-any`) and source distribution built via `setuptools.build_meta` without network access or
  installation; extracted wheel verified via `PYTHONPATH` for imports, `importlib.resources` (4 JSON manifests + 14
  generator scripts), `--version`, `--help` across all 44 subcommands, and `synthetic-demo`.
* CUDA `numerics-probe` verified on RTX 5090 under both `deterministic_fp32` and `historical` profiles with
  `--positive-control 1e-3`.
* Multi-thread CPU invariance caveat (`tests/test_network_invariance.py`): with 10 CPU threads, members of a tiny
  grouped network differed by up to `2.5e-5` (EEGNet) and `6.7e-4` (ShallowConvNet); with 1 thread the difference was
  `0`. Float64 grouped-vs-single agreement is tested in `tests/test_numerics.py`.
