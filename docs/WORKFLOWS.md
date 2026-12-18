# Workflows

Every command: `python -m eeg_label_auditing <command> --help` (with `PYTHONPATH=src`). Parameters of the analysis
runs reported in the manuscript: `configs/analysis_runs.json`. Outputs are unit files (one `.npz` per participant,
see UNIT_LAYOUT.md) and cohort-level JSON aggregates. No command prints participant-level values. Output folders are
created as needed. In the JSON aggregates an undefined statistic is written as `NaN` (Python `json`), which strict
JSON parsers reject.

The analysis commands (`matched-analyse`, `recovery`, `external-recipe-analyse`, `newcombe` and the sensitivity
commands) are deterministic given their input units. The refit commands fit decoders; classical refits are
deterministic on a given library stack. Network refits take `--numerics` and `--device` (docs/NUMERICS.md):
`historical` reproduces the library defaults of the archived refits, which allowed non-deterministic GPU algorithms,
so their predictions can differ between runs; `deterministic_fp32` is the proposed default for new training (pending
final author confirmation). Every command below that reproduces an archived network run names `--numerics historical`.
Outputs can also depend on the device, the library versions and the grouping of models into training blocks
(`--max-group`; never reduced silently).

## Experiment-to-command map

Reference seeds, doses, and streams are fixed in code and summarised in `configs/analysis_runs.json` (changing that
JSON does not alter CLI behaviour). Approximate resources refer to a multi-core CPU workstation (e.g. 10 cores) and a
single modern CUDA GPU (historical runs used an RTX 5090 with 32 GB VRAM).

| Experiment | Dataset / input | Commands in order | Profile / key seeds | Resources | Primary output |
|---|---|---|---|---|---|
| Eligibility & stores | Raw Dreyer2023, Lee2019, HS-Stroke | `eligibility`, `build-store` (`--recipe historical` for Lee2019 `c3`/`c4`) | deterministic CPU | CPU (tens of min per cohort) | `eligible.json`, `stores/*` |
| Integrity checks (E4) | Raw Dreyer2023 GDFs; stores; units | `integrity-raw`, `compare-stores`, `integrity-units` | local-only counts | CPU (minutes) | `e4_raw.json`, `integrity.json`, `e4_units.json` |
| Classical refits & recovery | Dreyer2023 (`83`) or Lee2019 (`40` / `14` pilot) store | `refits-classical`, `recovery --kind classical` (or `pilot`) | streams `1801`, `1802` | CPU (`--workers`, minutes–hours) | `units/classical_*`, `results/classical_*.json` |
| Low dose & exact-count (F1, F3, F4) | Dreyer2023 / Lee2019 historical store | `refits-lowdose --module F1\|F3\|F4`, `recovery --kind lowdose`, `cancellation` | streams `1931`, `1933`, `1935` | CPU (~20–25 min per cohort for F4) | `results/lowdose_*.json`, `results/f4_*.json` |
| Network refits & recovery | Dreyer2023 / Lee2019 store (`eeg.npy`) | `refits-network`, `recovery --kind network` | `--numerics historical` (or `deterministic_fp32`), seed `1805 + pid` | GPU recommended (`--shard i/n`, hours) | `units/net_*`, `results/network_*.json` |
| Matched-refit comparison (E1-P, S1–S10) | Dreyer2023 store + refit units + HS-Stroke copies | `matched-classical`, `matched-network`, `matched-analyse` | streams `1802`, `2101`, `2102`; `--numerics historical`; Newcombe m10 | CPU + GPU (hours) | `units/matched_*`, `results/matched.json` |
| DEAP segment audits | Raw DEAP `data_preprocessed_python` | `refits-deap`, `recovery --kind segment` | streams `1911`, `1912`, `1953`; `--numerics historical` for networks | CPU (band-power), GPU (networks) | `results/deap_*.json` |
| DEAP decomposition & LOTO | Raw DEAP + saved swap/thinning units | `deap-decompose-run/analyse`, `deap-loto-run/analyse` | `--numerics historical` for `-run` | GPU (`-run`), CPU (`-analyse`) | `results/deap_decomp.json`, `results/deap_loto.json` |
| HS-Stroke natural copies | HS-Stroke store (`v1`, optional `v3`) | `refits-copies`, `recovery --kind copies` | streams `1921`, `1922` | CPU (minutes) | `results/copies.json` |
| External recipe (E3) | Raw Dreyer2023 + `eligible.json` | `external-recipe-run`, `external-recipe-analyse` | stream `2103`, shuffle seed `42` | CPU (tens of min) | `results/external.json` |
| Label-free case | Lee2019 historical `c3/` store | `label-free --cohort lee2019` | stream `1941` | CPU (~9 min) | `results/label_free.json` |
| Post-outcome sensitivities | Completed units / aggregates | `contrast-table`, `interval-rules`, `waveform-weighting`, `compare-verdicts`, `--census`, `estar-inventory`, `decision-flags` | opt-in; defaults unchanged | CPU (seconds–minutes) | `results/ra1..ra7`, `results/e2` |
| Temporal-structure checks | Completed units / window stores | `neighbour-labels`, `blocked-reference`, `label-sequence` (re-derived) | CPU | CPU (seconds–5 min) | `results/neighbour.json`, `blocked.json`, `seq.json` |
| Thinning & fold-coupling (analysis) | Completed thinning & swap units | `thinning-analyse`, `thinning-c2s` | CPU (training runners not included) | CPU (seconds) | `results/thin_*.json`, `c2s_fc.json` |
| Numerical diagnostics (D+) | Synthetic or paired 31-run unit folders | `numerics-probe`, `numerics-compare`, `numerics-rerun` (dry-run default), `numerics-gates`, `numerics-analyse` | bootstrap seed `7121306` | CPU/GPU (full 555-row campaign ~50 GPU h; blanket `--execute` refused) | `probe/`, `plan/`, `GATES.json`, `d1/` |
| Manuscript figures & tables | External pinned archive inputs (`manifest.json`) | `make-displays`, `verify-inline-tables` | matplotlib `3.10.7` + GNU FreeFont for byte equality | CPU (~30 s) | `displays/`, `inline_check/` |

## 1. Data and window stores

```bash
python -m eeg_label_auditing eligibility --data "<Dreyer2023>/BCI Database/Signals" --out eligible.json
python -m eeg_label_auditing build-store --cohort dreyer2023 --data "<Dreyer2023>/BCI Database/Signals" \
    --eligible eligible.json --out stores/dreyer2023
python -m eeg_label_auditing build-store --cohort lee2019 --data "<Lee2019 MAT folder>" --out stores/lee2019
python -m eeg_label_auditing build-store --cohort lee2019 --recipe historical --data "<Lee2019 MAT folder>" --out stores/lee2019_historical
python -m eeg_label_auditing build-store --cohort hsstroke --data "<HS-Stroke v1_sourcedata>" \
    [--v3 "<HS-Stroke v3_sourcedata>"] --out stores/hsstroke
```

Local-only integrity commands (counts and booleans only in `--out`; raw digests and participant strings are never
printed or written unless `--private-digests` / `--write-private-hashes` is requested, written outside Git with mode
`0600`):

```bash
python -m eeg_label_auditing integrity-raw --data "<Dreyer2023>/BCI Database/Signals" \
    [--sha256-json ref_hashes.json] [--eligible eligible.json] [--private-digests digests_private.json] --out e4_raw.json
python -m eeg_label_auditing integrity-units --meta stores/dreyer2023/meta.npz \
    --store c1:units/classical_dreyer:c1_classical --out e4_units.json
```

`compare-stores --new <rebuilt store> --old <earlier store> --out integrity.json` compares two stores by tolerance tier
(counts only; exit code 5 if the pass rule fails).

`--recipe historical` writes the two Lee2019 stores of the earlier analyses: `c3/` (whole-trial 4-s windows, the
store of `label-free`) and `c4/` (six 2-s windows including the pre-cue window, `session` in meta). Rebuilt on all
54 real Lee2019 participants (108 raw MAT files, 21,600 trials), both `c3` (21,600 windows) and `c4` (129,600 windows)
matched the archived historical stores bitwise (`T0` 100 %, `T1 = T2 = 0`, `max_relative_frobenius = 0.0`,
`max_abs_difference = 0.0`, all 7 metadata arrays exact via `compare-stores`). Its 2-s windows differ from the package
recipe only in the summation order of the OAS diagonal (largest relative difference 2.2e-16 on synthetic data).

## 2. Own-label refits and recovery (classical decoders)

```bash
python -m eeg_label_auditing refits-classical --store stores/dreyer2023 --cohort dreyer2023 --out units/classical_dreyer
python -m eeg_label_auditing refits-classical --store stores/dreyer2023 --cohort dreyer2023 --decoders TSMLP \
    --pipelines G500,W500 --no-selection --refits 0.05:20,0.5:4 --out units/classical_dreyer_mlp
python -m eeg_label_auditing recovery --kind classical --units units/classical_dreyer units/classical_dreyer_mlp \
    --out results/classical_dreyer.json
```

Lee2019: the same with `--cohort lee2019` (stage `confirmatory`, 40 participants). The 14 pilot participants:
`--stage pilot --refits ""` with `--scheme partition_v1` (the first pilot) or `--scheme bernoulli_v2` (its amendment),
then `pilot --units ...` for the cohort cells (the cited `cells` block of the historical pilot analysis; pass
`--full` to also emit the uncited exploratory `recovery`, `recovery_multi_dose`, `ranking` and `beta_by_dose` blocks
matching the committed v2 analyser; the earlier v1 aggregate was written by an uncommitted revision lacking `shift_*_probit`
and `score_mid` keys). `recovery --variant HTc|HT|ARMS_C` gives the estimator sensitivity analyses.

## 3. Low dose and exact-count flips

```bash
python -m eeg_label_auditing refits-lowdose --store stores/dreyer2023 --cohort dreyer2023 --module F1 --out units/f1_dreyer
python -m eeg_label_auditing refits-lowdose --store stores/dreyer2023 --cohort dreyer2023 --module F3 --out units/f3_dreyer
python -m eeg_label_auditing recovery --kind lowdose --units units/classical_dreyer --lowdose-units units/f1_dreyer \
    --exact-units units/f3_dreyer --out results/lowdose_dreyer.json
python -m eeg_label_auditing refits-lowdose --store stores/dreyer2023 --cohort dreyer2023 --module F4 --out units/f4_dreyer
python -m eeg_label_auditing cancellation --units units/f4_dreyer --cohort dreyer2023 --out results/f4_dreyer.json
```

F3 (exact-count flips on G500, reference tau) and F4 (independent against exact-count flips on N2000/G2000, the
cancellation check on a weak leak) are different analyses. The historical F4 run saved no units; a full CPU rerun from
the historical covariance stores reproduced the archived F4 aggregates to `6.94e-18` (Dreyer2023, 83 participants,
431 leaves) and `3.47e-18` (Lee2019, 54 participants, 431 leaves), with exact design-stream agreement via
`integrity-units` (`f4` preset).

## 4. Networks (GPU recommended)

```bash
python -m eeg_label_auditing build-store ...            # the EEG windows are written with the covariances
python -m eeg_label_auditing refits-network --store stores/dreyer2023 --cohort dreyer2023 --pipelines G500,W500 --numerics historical --out units/net_dreyer_s0
python -m eeg_label_auditing refits-network --store stores/dreyer2023 --cohort dreyer2023 --pipelines G2000,N2000 --numerics historical --out units/net_dreyer_s0_x
python -m eeg_label_auditing refits-network --store stores/dreyer2023 --cohort dreyer2023 --seed-offset 1000 --numerics historical --out units/net_dreyer_s1000
python -m eeg_label_auditing recovery --kind network --units units/net_dreyer_s0 units/net_dreyer_s0_x --out results/network_dreyer.json
```

Lee2019: the first G500/W500 network refits used the final-epoch trainer (`--trainer final`); the per-epoch analysis
used separate units with `--seed-offset 1000` (`recovery --kind network --epochs-units ...`). `--shard i/n` splits
participants across processes or machines.

## 5. Matched-refit audit comparison (Dreyer2023)

Run section 6's `refits-copies` first: `matched-analyse --copies` reads its units (the HS-Stroke IRL units of S7).

```bash
python -m eeg_label_auditing matched-classical --store stores/dreyer2023 --refits units/classical_dreyer \
    --refits-mlp units/classical_dreyer_mlp --out units/matched_classical
python -m eeg_label_auditing matched-network --store stores/dreyer2023 --refits units/net_dreyer_s0 units/net_dreyer_s0_x \
    --numerics historical --out units/matched_network
python -m eeg_label_auditing matched-network ... --arms ld10 --numerics historical --out units/matched_network_ld10   # LD contingency
python -m eeg_label_auditing matched-analyse --refits units/classical_dreyer --refits-mlp units/classical_dreyer_mlp \
    --matched units/matched_classical --network-refits units/net_dreyer_s0 units/net_dreyer_s0_x \
    --matched-network units/matched_network --matched-network-ld10 units/matched_network_ld10 \
    --network-refits-seed1000 units/net_dreyer_s1000 --copies units/copies --out results/matched.json
```

`matched-analyse` first checks that the parity refits of four participants reproduce the stored refits (classical
gate; `--no-parity-gate` skips it). It then chooses the source of the network LD arm: the stored refits or the ld10
contingency. The network parity check covers both networks (EEGNet and Shallow), so run `matched-network` with the
default `--nets`. `--newcombe-method 8` reproduces the legacy intervals.

Output keys keep the names of the original analysis output, so that aggregates can be compared leaf by leaf:
`E1_P_primary_k10`, `S1_strong_and_selection_paths`, `S2_primary_contrasts_k4`, `S2_classical_k20`,
`S3_permutation_nulls`, `S5_cost`, `S6_structural_A4`, `S7_hsstroke_irl_units`, `S8_common_statistic_HTc_k10`,
`S9_oracle_permf_k10`, `S10_seed_dependence_LD`, `detection_table_classical`, `detection_table_network`. There is
no S4 key. The glossary below explains the codes.

## 6. Realistic cases

```bash
python -m eeg_label_auditing refits-deap --data "<DEAP>/data_preprocessed_python" --task valence --decoders bandpower --out units/deap_valence
python -m eeg_label_auditing refits-deap --data "<DEAP>/data_preprocessed_python" --task arousal --decoders bandpower --out units/deap_arousal
python -m eeg_label_auditing refits-deap --data "<DEAP>/data_preprocessed_python" --task valence --decoders networks --numerics historical --out units/deap_networks
python -m eeg_label_auditing recovery --kind segment --units units/deap_valence --q 0.05 --out results/deap_valence.json
python -m eeg_label_auditing recovery --kind segment --units units/deap_networks --q 0.10 --out results/deap_networks.json
python -m eeg_label_auditing refits-copies --store "<prepared HS-Stroke store>" --out units/copies
python -m eeg_label_auditing recovery --kind copies --units units/copies --out results/copies.json
python -m eeg_label_auditing external-recipe-run --data "<Dreyer2023>/BCI Database/Signals" --eligible eligible.json --out units/external
python -m eeg_label_auditing external-recipe-analyse --units units/external --out results/external.json
python -m eeg_label_auditing label-free --store stores/lee2019_historical/c3 --cohort lee2019 --out results/label_free.json
```

Exploratory DEAP reference-dependence and thinning / fold-coupling commands:

```bash
# DEAP decomposition (R20-X) and LOTO reference (R20-Y); GPU training for -run, CPU for -analyse
python -m eeg_label_auditing deap-decompose-run --data "<DEAP>/data_preprocessed_python" --arm x1 --numerics historical --out units/deap_x1
python -m eeg_label_auditing deap-decompose-analyse --ref units/deap_net --a03 units/deap_a03 --f units/deap_f \
    --x1 units/deap_x1 --x2 units/deap_x2 --a03s units/deap_a03s --fs units/deap_fs --out results/deap_decomp.json
python -m eeg_label_auditing deap-loto-run --data "<DEAP>/data_preprocessed_python" --numerics historical --out units/deap_loto
python -m eeg_label_auditing deap-loto-analyse --loto units/deap_loto --ref units/deap_net \
    --x1 units/deap_x1 --x2 units/deap_x2 --out results/deap_loto.json

# Thinning (R19-G) and DEAP C2S stratified-thinning control / fold coupling
python -m eeg_label_auditing thinning-analyse --cohort dreyer2023 --units units/thin_dreyer \
    --swap units/classical_dreyer --out results/thin_dreyer.json
python -m eeg_label_auditing thinning-c2s --mode fold-coupling --swap units/deap_net \
    --dw units/deap_dw --dg units/deap_dg --f units/deap_f --out results/c2s_fc.json
```

## 7. Intervals

```bash
python -m eeg_label_auditing newcombe 5 9 36 33              # both, A only, B only, neither; method 10
python -m eeg_label_auditing newcombe 5 9 36 33 --method 8   # legacy
```

## 8. Post-outcome sensitivity analyses (defaults leave every reported output unchanged)

```bash
python -m eeg_label_auditing matched-analyse ... --sensitivity ra1 census parity-strata --out results/matched_ra.json
python -m eeg_label_auditing contrast-table --analysis results/matched_ra.json --out results/ra1         # RA-1
python -m eeg_label_auditing recheck-contrasts --table results/ra1/RA1_contrasts.tsv --out results/ra1_check
python -m eeg_label_auditing interval-rules --input segment:deap_arousal=results/deap_arousal.json ... --out results/ra2  # RA-2 (standalone)
python -m eeg_label_auditing interval-rules --archive <archive root> --out results/ra2                   # RA-2 (archive layout)
python -m eeg_label_auditing waveform-weighting --units units/copies --check-flip-stream --out results/ra3  # RA-3
python -m eeg_label_auditing recovery --kind classical --units ... --a0-clip n0 --out results/classical_n0.json
python -m eeg_label_auditing compare-verdicts --base results/classical_dreyer.json --alternative results/classical_n0.json --out results/ra4
python -m eeg_label_auditing recovery --kind classical --units ... --census results/ra5_census.tsv --out results/x.json  # RA-5
python -m eeg_label_auditing estar-inventory --inventory <displays>/figure_data/PLOTTED_figS_estar_inventory.tsv \
    --archive <archive root> --out results/ra7                                                         # RA-7
python -m eeg_label_auditing decision-flags --study dreyer=classical:R.json,ARMS_C.json ... --out results/e2   # 9 of 128
python -m eeg_label_auditing label-sequence --units units/classical_dreyer --label dreyer2023 --out results/seq.json
```

Exploratory temporal-structure checks (no protocol was declared for them):

```bash
python -m eeg_label_auditing neighbour-labels --units units/classical_dreyer units/classical_dreyer_mlp --cohort dreyer2023 --out results/neighbour.json
python -m eeg_label_auditing blocked-reference --store stores/dreyer2023 --cohort dreyer2023 --out results/blocked.json
```

RA-1: LD scored with HTc against IRL with rho (Holm over 7); the frozen E1-P (Holm over 14) and S8 rows stay as
reported. RA-2: per-study interval rules stay primary; uniform Path A or B is a sensitivity analysis. RA-3: waveform-
flip cells (distinct intervention unit) reweighted without retraining. RA-4: clip count of A0 in E*. RA-5: edge-case
census, nothing imputed. RA-6: parity by recorded `max_group`, descriptive. RA-7: 58 distinct cells + 6 nested rows.
`label-sequence` is a re-derived recipe for an aggregate whose original producer script was never committed (on the real
Lee2019 and Dreyer2023 labels, means, expected-shuffled values, and 95 % *t*-interval limits match the archived
aggregate to `0.0`, while *z*-intervals differ by `~7e-5` to `1.4e-4`; the original script provenance remains absent).

Planned-versus-actual CLI mapping (defaults on `recovery` are unchanged):

| Earlier planned option | Actual command | Note |
|---|---|---|
| `recovery --interval-rule` | `interval-rules` | operates on archived cohort-level recovery aggregates |
| `recovery --weighting waveform` | `waveform-weighting` | operates on HS-Stroke copies units; keeps waveform-flip cells separate |
| `numerics-rerun` | `numerics-rerun` | added with `numerics-gates` and `numerics-analyse` (section 10); dry-run default |

## 9. Figures and tables of the manuscript

```bash
python -m eeg_label_auditing make-displays --inputs-dir <local inputs folder> --out displays/ [--manuscript-readback] [--strict]
python -m eeg_label_auditing make-displays --archive <research archive root> --out displays/ [--manuscript-readback] [--strict]
python -m eeg_label_auditing verify-inline-tables --inputs-dir <local inputs folder> --out inline_check/
```

**Important scope note (not standalone from scratch):** `make-displays` requires the 29 pinned display inputs, 1
reference table copy (`tab_e1_primary.tex`), and (with `--manuscript-readback`) 17 readback inputs listed with their
SHA-256 digests in `src/eeg_label_auditing/displays/manifest.json`. None of these files is shipped in this repository.
While the primary cohort aggregate JSONs (`C1_*`, `R19_A_*`, `R19_C*`, `R19_D_*`, `R21C_E1_results.json`, `RA1..RA7`,
`D1_DETECTIONS.tsv`, `D1_NOISE_SHARE.tsv`, `D1_PREDICTION_AGREEMENT.tsv`) are produced by the experimental workflows
above, several intermediate inputs were assembled during the private publication-archive stage and **do not** have a
standalone from-scratch builder in this repository:

* Intermediate TSV summaries (`T_E1_families_unrounded.tsv`, `T_E1_families_corrected_unrounded.tsv`,
  `T_Estar_errors_all_cells.tsv`, `T_S3_permutation_nulls_unrounded.tsv`, `T_cost_per_refit.tsv`,
  `T_detection_budget_unrounded.tsv`, `T_guard_cells.tsv`, `T_recovery_cells_unrounded.tsv`,
  `PLOTTED_fig_recovery.tsv`, `PLOTTED_figS_estar_inventory.tsv`, `D1_FAMILIES.tsv`, `D1_RECOVERY.tsv`).
* Curated literature-comparison evidence (`COMPARISON_TABLE_EVIDENCE.tsv`), figure style configuration
  (`figure_style.json`), reference table copy (`tab_e1_primary.tex`), and manuscript sources (`main.tex`,
  `supplement.tex`).
* Readback-only records (`thread_check.json`, `R24D1_V2/REPORT.md`, `R20_NEGATIVE_EVIDENCE_LEDGER.md`,
  `R21C_E2_reproduction_gate.json`).

Accordingly, `make-displays` and `verify-inline-tables` verify and regenerate the archived manuscript figures and tables
only when those external pinned files are supplied; this repository does not claim standalone from-scratch regeneration
of the publication displays. When run, `make-displays` copies the inputs into a temporary work tree, runs the vendored
generators (`displays/VENDOR.json`), applies declared post-generation table edits (`displays/post_edits.json`), and
compares every output against disk references or manifest SHA-256 digests. `DISPLAY_RECEIPT.json` records
`data_tables_ok`, `figure_bytes_ok`, `environment_font_ok`, and `environment_matplotlib_matches_pin` separately. Figures
need the GNU FreeFont TrueType files at the paths named in `figure_style.json`. `verify-inline-tables` checks 24 numeric
and status entries in the two hand-typed inline tables (`tab:motivation`, `tab:status`) against
`displays/inline_tables.json` without editing the manuscript.

## 10. Numerical diagnostics and orchestration

```bash
python -m eeg_label_auditing numerics-probe --device cuda --numerics deterministic_fp32 --positive-control 1e-3 --out probe/
python -m eeg_label_auditing numerics-compare --a units/run_a --b units/run_b --out compare/
python -m eeg_label_auditing numerics-rerun --plan matrix --out plan/                  # dry-run: 555-row matrix
python -m eeg_label_auditing numerics-gates --d0-summary D0_SUMMARY.json --out GATES.json
python -m eeg_label_auditing numerics-analyse --realization R0=units/r0 A=units/a --net Shallow --group R480 --out d1/
```

`numerics-probe` uses synthetic data only; `numerics-compare` compares two executions of the same refits (prediction
agreement, execution-noise share of the per-refit accuracy). `numerics-rerun` defaults to dry-run and refuses blanket
execution (no 50-hour GPU campaign); pass `--execute` with explicit `--job-index`, `--realization` or `--stage` for
targeted synthetic probe jobs. See docs/NUMERICS.md for what these do and do not show.

## Glossary of codes kept from the original analysis

| Code | Meaning |
|---|---|
| G500, G1000, G2000 | trial-grouped reference pipelines (all windows of a trial in one fold), 0.5-, 1- or 2-s window spacing |
| W500, W1000 | window-level routes (windows of one trial may sit in training and test folds) |
| N2000 | non-overlapping windows, folds over windows |
| Sin, Sout | TS+LR with supervised feature selection inside / outside the cross-validation folds |
| S, S0 | networks: best-test-epoch selection, and the same selection made, for each test trial, on the fold's other held-out trials (the scored trial left out) |
| DG, DW; HR, HG | DEAP segments: trial-grouped reference (DG) and window-level route (DW); HS-Stroke: folds over rows (route, HR) and over distinct waveforms (reference, HG) |
| LD, IRL, PERM-F, PERM-RF, HTc | audit arms: low-dose own-label flips, independent random labels (q = 0.5), permuted labels with fixed folds, permuted labels with refreshed folds, the common Horvitz-Thompson statistic |
| E1_P | primary matched-refit family: N2000 at k = 10 refits, LD vs IRL and LD vs PERM-F for each decoder (Holm over 14 tests) |
| F1, F3 (`refits-lowdose --module`) | low-dose flips (q = 0.0125) and exact-count flips per class |
| C0-C5, H0-H9, A4 | decision families of the recovery analyses (classical C, network H) and the structural check of the matched analysis |
| q, k | flip dose (probability) and number of refits per dose |

## Scope and unsupported parts

The table below summarises items that have no command here or carry specific scope limits (see `PROVENANCE.md` for full
parity coverage).

| Analysis | Status / scope limit |
|---|---|
| Thinning and fold-coupling training runners (R19-G, C2S) | Analysis commands (`thinning-analyse`, `thinning-c2s`) are included and verified on all 8 archived unit sets (`<= 1.11e-16`); the exploratory GPU/CPU thinning training runners are not included. |
| F2 data-size ablation (0.25 / 0.50 fractions) | Not exposed as a standalone refit runner or CLI flag on `recovery --kind lowdose` (internal helpers were verified against the 16 archived F2 census rows and the `0.011 pp` RA-4 cell). |
| Label-sequence structure (`label-sequence`) | **Re-derived recipe:** the original producer script was not preserved. On real Lee2019 and Dreyer2023 labels, means, expected-shuffled values, and 95 % *t*-intervals match the archived aggregate to `0.0` (*z*-intervals differ by `~7e-5`–`1.4e-4`). |
| Blanket 50-hour numerical-diagnostic GPU campaign (D+) | `numerics-rerun` defaults to dry-run (exact 555-row matrix) and refuses blanket execution. `numerics-gates` and `numerics-analyse` are included; the 1,660 saved real-data rerun units were not directly replayed in the release verification environment (only `R0` replay, 180/180 rows exact). |
| DEAP raw-data training execution | `refits-deap`, `deap-decompose-run`, and `deap-loto-run` are included and verified end to end on synthetic `.dat` inputs (including CUDA); analyses (`recovery --kind segment`, `deap-decompose-analyse`, `deap-loto-analyse`) were verified on real 32-participant units. Raw DEAP requires a user-obtained EULA copy and was outside the release verification environment. |
| Raw-file SHA-256 audit for Lee2019 | `integrity-raw` covers Dreyer2023 (516 GDFs verified). For Lee2019, use `build-store --cohort lee2019 --recipe historical` and `compare-stores`. |
| Earlier internal ordering audit and blind-spot duplicates pilot | Out of scope (internal audit tooling and uncited exploratory pilot; not included). `decision-flags` covers the 9/128 cross-variant recount. |
| Manuscript figures, tables, and inline-table checks | `make-displays` and `verify-inline-tables` require external pinned cohort-level inputs listed in `displays/manifest.json` (none shipped; not standalone from scratch — see section 9). |
| E* inventory input (`estar-inventory`) | Requires a user-supplied inventory TSV (e.g. `PLOTTED_figS_estar_inventory.tsv`) and a directory holding recovery aggregates at the referenced relative paths. |
