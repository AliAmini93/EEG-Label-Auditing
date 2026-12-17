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
so their predictions can differ between runs; `deterministic_fp32` is the proposed default for new training (owner
decision pending). Every command below that reproduces an archived network run names `--numerics historical`.
Outputs can also depend on the device, the library versions and the grouping of models into training blocks
(`--max-group`; never reduced silently).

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
python -m eeg_label_auditing interval-rules --archive <archive root> --out results/ra2                   # RA-2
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
python -m eeg_label_auditing make-displays --archive <research archive root> --out displays/ [--manuscript-readback] [--strict]
python -m eeg_label_auditing make-displays --inputs-dir <local inputs folder> --out displays/ [--manuscript-readback] [--strict]
python -m eeg_label_auditing verify-inline-tables --archive <research archive root> --out inline_check/
```

Copies the declared cohort-level inputs (29 display inputs, 1 reference table copy, and 17 readback inputs with
`--manuscript-readback`; SHA-256 checked against `src/eeg_label_auditing/displays/manifest.json`) into a temporary
work tree, runs the archived generators (vendored, `displays/VENDOR.json`), applies the declared post-generation table
edits (`displays/post_edits.json`) and checks every output against the archive (or against the manifest reference
SHA-256 when archived output files are absent on disk). `--inputs-dir` runs without a full research checkout and lists
all missing inputs together if any are absent. `DISPLAY_RECEIPT.json` records `data_tables_ok`, `figure_bytes_ok`,
`environment_font_ok` and `environment_matplotlib_matches_pin` separately. Figures need the GNU FreeFont TrueType files
at the paths named in the archived figure style. The two hand-typed inline tables (`tab:motivation`, `tab:status`) are
not regenerated; `verify-inline-tables` checks their 24 numeric/status entries against `displays/inline_tables.json`
and the manuscript `.tex` sources without modifying them.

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

## Unsupported parts

The workflows below have no command here or have remaining scope limits. The manuscript states their numbers from the
original analysis outputs (see PROVENANCE.md for exact real-data parity scope).

| Analysis | Status / reason |
|---|---|
| Exact-count flips on a weak leak (cancellation check, F4) | **Supported and verified:** `refits-lowdose --module F4` and `cancellation`; full CPU reruns from historical stores matched archived aggregates to `6.94e-18` (Dreyer2023, 83) and `3.47e-18` (Lee2019, 54). |
| Thinning analyses and fold-coupling controls (R19-G, C2S) | **Analysis ported and verified:** `thinning-analyse` and `thinning-c2s` (`<= 1.11e-16` on all 6 mounted unit sets); training runners are not ported (exploratory; historical GPU runs were non-deterministic). |
| Neighbour-label, blocked-reference and label-sequence analyses | **Supported:** `neighbour-labels` (7/9 mounted dirs verified `<= 1.39e-17`; 2 Lee2019 network dirs unmounted), `blocked-reference` (Dreyer2023 & Lee2019 CPU reruns verified `<= 1.11e-16`), `label-sequence` (re-derived; means, expected-shuffled and 95 % *t*-intervals match to `0.0`, original producer script never committed). |
| DEAP decomposition (R20-X) and LOTO reference (R20-Y) | **Supported:** `deap-decompose-analyse` (404 leaves, `0.0`) and `deap-loto-analyse` (114 leaves, `0.0`) verified on the 32 mounted units; `deap-decompose-run` and `deap-loto-run` ported with `--numerics` (tested synthetically; raw DEAP requires EULA and legacy GPU training is not bit-reproducible). |
| F2 data-size ablation (0.25 / 0.50 fractions) | Not exposed as a standalone CLI flag on `recovery --kind lowdose` (internal `recovery.f_cells` and `ra.census_parts` verified against the 16 archived F2 census rows and the `0.011237 pp` RA-4 cell on `f2_dreyer2023_025`). |
| Historical blanket 50-hour D+ GPU campaign | Not executed by default: `numerics-rerun` defaults to dry-run (555-row matrix exact) and refuses blanket execution; `numerics-gates` (exact) and `numerics-analyse` (R0 replay 180/180 rows, `0.0`) are ported. |
| Recomputations and ordering audit of the earlier analyses | Not ported (internal audit tooling); `decision-flags` covers the 9/128 cross-variant recount. |
| Blind-spot duplicates pilot | Not ported (exploratory). |
| Pilot aggregate analysis (Lee2019, 14 participants) | **Supported:** `pilot` emits cited `cells` (`<= 1.11e-16` on v1 and v2); `pilot --full` adds `recovery`, `recovery_multi_dose`, `ranking` and `beta_by_dose` matching committed v2 (24,255 leaves `<= 4.44e-16`; 14,349 shared v1 leaves `<= 2.22e-16`; v1 writer was an uncommitted earlier revision lacking 183 keys). |
| Cross-variant decision-flag count (E2, 9 of 128) | **Supported:** `decision-flags` + `recovery --variant ARMS_C`; 98/98 recovery flags across 9 mounted studies verified exact (8 changed: 6 + 2); 30 flags (1 changed) in `R19A_lee2019` unmounted in verification environment (128 total, 9 changed verified from archived aggregate). |
| Data-integrity rebuild (E4) | **Supported:** `build-store`, `compare-stores`, `integrity-raw` (E4-0..E4-4 local-only, 516 GDFs verified, 0 digests in `--out`), and `integrity-units` (E4-8/9, 7 Dreyer2023 stores + 2 F4 stores all equal). |
| HS-Stroke store builder | **Supported:** `build-store --cohort hsstroke` (clean-room; 14 participants, 278 sessions, 57,902 instances, 23,382 distinct waveforms, `covs.npy` and `eeg.npy` verified bitwise exact against archived G2). |
| Lee2019 historical store builder (`c3` and `c4`) | **Supported:** `build-store --cohort lee2019 --recipe historical` verified bitwise exact (`T0` 100 %) on all 54 real participants; raw-file SHA-256 and duplicate-window audits are not ported for Lee2019 (only Dreyer2023 via `integrity-raw`). |
| Figures and manuscript tables | **Supported:** `make-displays` (`--archive` or `--inputs-dir`, 41/41 verified); inline hand-typed tables (`tab:motivation`, `tab:status`) are verified via `verify-inline-tables` (24/24) rather than regenerated. Cohort-level aggregates are not shipped pending owner decision OD-4. |
