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
```

`compare-stores --new <rebuilt store> --old <earlier store> --out integrity.json` compares two stores by tolerance tier
(counts only; exit code 5 if the pass rule fails).

`--recipe historical` writes the two Lee2019 stores of the earlier analyses: `c3/` (whole-trial 4-s windows, the
store of `label-free`) and `c4/` (six 2-s windows including the pre-cue window, `session` in meta). On synthetic MAT
files it is bitwise equal to the historical builder. Its 2-s windows differ from the package recipe only in the
summation order of the OAS diagonal (largest relative difference 2.2e-16 on synthetic data). Neither recipe has been
compared with the historical stores built from the real files.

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
then `pilot --units ...` for the cohort cells (the `cells` block of the historical pilot analysis; its recovery,
ranking and multi-dose blocks were not cited and are not ported). `recovery --variant HTc|HT|ARMS_C` gives the estimator sensitivity analyses.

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
cancellation check on a weak leak) are different analyses. The historical F4 run saved no units, so this F4
workflow has been checked against the historical code on synthetic inputs only (flips identical, per-participant
values identical, cohort aggregation within 1.4e-17); parity with the archived F4 aggregates needs a full rerun.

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
`label-sequence` is a re-derived recipe for an aggregate whose producer was not preserved (parity not verified).

## 9. Figures and tables of the manuscript

```bash
python -m eeg_label_auditing make-displays --archive <research archive root> --out displays/ [--manuscript-readback] [--strict]
```

Copies the 29 declared cohort-level inputs (SHA-256 checked against `src/eeg_label_auditing/displays/manifest.json`)
into a temporary work tree, runs the archived generators (vendored, `displays/VENDOR.json`), applies the declared
post-generation table edits (`displays/post_edits.json`) and reads every output back against the archive
(`DISPLAY_READBACK.tsv`, `DISPLAY_RECEIPT.json`). Figures need the GNU FreeFont TrueType files at the paths named in
the archived figure style. Inline tables typed in the manuscript source are not generated (see the archive report).

## 10. Numerical diagnostics

```bash
python -m eeg_label_auditing numerics-probe --device cuda --numerics deterministic_fp32 --positive-control 1e-3 --out probe/
python -m eeg_label_auditing numerics-compare --a units/run_a --b units/run_b --out compare/
```

`numerics-probe` uses synthetic data only; `numerics-compare` compares two executions of the same refits (prediction
agreement, execution-noise share of the per-refit accuracy). See docs/NUMERICS.md for what these do and do not show.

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

These reported analyses have no workflow here. The manuscript states their numbers from the original
analysis outputs.

| Analysis | Reason |
|---|---|
| Exact-count flips on a weak leak (cancellation check) | `refits-lowdose --module F4` and `cancellation`; parity with the archived aggregates not verified (the historical run saved no units) |
| Thinning analyses and fold-coupling controls of the DEAP networks | not ported (exploratory) |
| Neighbour-label and blocked-reference analyses | `neighbour-labels` and `blocked-reference` (equal to the historical code on synthetic inputs; real-data parity not verified: the historical inputs are private units of nine directories and the historical Lee2019 store, see the store-builder row); the label-sequence aggregate, which never had a committed producer, has a re-derived recipe (`label-sequence`) |
| DEAP decomposition and leave-one-trial-out reference (reference dependence) | not ported (GPU, exploratory) |
| Recomputations, decision-flag extraction and ordering audit of the earlier analyses | not ported (audit tooling) |
| Blind-spot duplicates pilot | not ported (exploratory) |
| Pilot aggregate analysis (Lee2019, 14 participants) | `pilot` ports the cited `cells` block (equal to the historical code on synthetic units; the archived pilot units are private, so real-data parity is not verified); recovery, ranking and multi-dose blocks not ported. The first pilot's aggregate was written by an uncommitted version of the historical analyser. |
| Cross-variant decision-flag count of the estimator sensitivity analysis | `decision-flags` (per-variant outputs from `recovery --variant`); recount of the archived aggregate verified (9 of 128) |
| Data-integrity rebuild (window store rebuilt and compared) | `build-store`, then `compare-stores` (meta equality and the EEG/covariance tolerance tiers, counts only); the raw-file digest and duplicate-window stages are not included (they need identifying digests) and the stream re-derivation of stored units is not a command |
| HS-Stroke store builder | not ported (built by earlier code of the related study); the copies workflow takes a prepared store (UNIT_LAYOUT.md) |
| Whole-trial 4-s Lee2019 covariance store used by the label-free case | `build-store --cohort lee2019 --recipe historical` (c3/); bitwise equal to the historical builder on synthetic MAT files; not compared with the historical store on the real files |
| Lee2019 historical store builder differences | `build-store --cohort lee2019 --recipe historical` ports the earlier builder (6 windows, `session`, historical OAS summation order); its raw-file SHA-256 and duplicate-window audits are not included (they need identifying hashes) |
| Figures and manuscript tables | generated tables and all figures: `make-displays` (section 9); tables typed by hand in the manuscript source are not generated |
