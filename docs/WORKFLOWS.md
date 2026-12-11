# Workflows

Every command: `python -m eeg_label_auditing <command> --help` (with `PYTHONPATH=src`). Parameters of the analysis
runs reported in the manuscript: `configs/analysis_runs.json`. Outputs are unit files (one `.npz` per participant,
see UNIT_LAYOUT.md) and cohort-level JSON aggregates. No command prints participant-level values. Output folders are
created as needed. In the JSON aggregates an undefined statistic is written as `NaN` (Python `json`), which strict
JSON parsers reject.

The analysis commands (`matched-analyse`, `recovery`, `external-recipe-analyse`, `newcombe`) are deterministic given
their input units. The refit commands fit decoders; classical refits are deterministic on a given library stack,
network refits depend on device, library versions and the grouping of models into training blocks (`--max-group`).

## 1. Data and window stores

```bash
python -m eeg_label_auditing eligibility --data "<Dreyer2023>/BCI Database/Signals" --out eligible.json
python -m eeg_label_auditing build-store --cohort dreyer2023 --data "<Dreyer2023>/BCI Database/Signals" \
    --eligible eligible.json --out stores/dreyer2023
python -m eeg_label_auditing build-store --cohort lee2019 --data "<Lee2019 MAT folder>" --out stores/lee2019
```

## 2. Own-label refits and recovery (classical decoders)

```bash
python -m eeg_label_auditing refits-classical --store stores/dreyer2023 --cohort dreyer2023 --out units/classical_dreyer
python -m eeg_label_auditing refits-classical --store stores/dreyer2023 --cohort dreyer2023 --decoders TSMLP \
    --pipelines G500,W500 --no-selection --refits 0.05:20,0.5:4 --out units/classical_dreyer_mlp
python -m eeg_label_auditing recovery --kind classical --units units/classical_dreyer units/classical_dreyer_mlp \
    --out results/classical_dreyer.json
```

Lee2019: the same with `--cohort lee2019` (stage `confirmatory`, 40 participants). The 14 pilot participants:
`--stage pilot --refits ""` with `--scheme bernoulli_v2` or `--scheme partition_v1` (the pilot used whole schemes;
its aggregate analysis is not ported). `recovery --variant HTc|HT|ARMS_C` gives the estimator sensitivity analyses.

## 3. Low dose and exact-count flips

```bash
python -m eeg_label_auditing refits-lowdose --store stores/dreyer2023 --cohort dreyer2023 --module F1 --out units/f1_dreyer
python -m eeg_label_auditing refits-lowdose --store stores/dreyer2023 --cohort dreyer2023 --module F3 --out units/f3_dreyer
python -m eeg_label_auditing recovery --kind lowdose --units units/classical_dreyer --lowdose-units units/f1_dreyer \
    --exact-units units/f3_dreyer --out results/lowdose_dreyer.json
```

## 4. Networks (GPU recommended)

```bash
python -m eeg_label_auditing build-store ...            # the EEG windows are written with the covariances
python -m eeg_label_auditing refits-network --store stores/dreyer2023 --cohort dreyer2023 --pipelines G500,W500 --out units/net_dreyer_s0
python -m eeg_label_auditing refits-network --store stores/dreyer2023 --cohort dreyer2023 --pipelines G2000,N2000 --out units/net_dreyer_s0_x
python -m eeg_label_auditing refits-network --store stores/dreyer2023 --cohort dreyer2023 --seed-offset 1000 --out units/net_dreyer_s1000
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
    --out units/matched_network
python -m eeg_label_auditing matched-network ... --arms ld10 --out units/matched_network_ld10      # LD contingency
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
python -m eeg_label_auditing refits-deap --data "<DEAP>/data_preprocessed_python" --task valence --decoders networks --out units/deap_networks
python -m eeg_label_auditing recovery --kind segment --units units/deap_valence --q 0.05 --out results/deap_valence.json
python -m eeg_label_auditing recovery --kind segment --units units/deap_networks --q 0.10 --out results/deap_networks.json
python -m eeg_label_auditing refits-copies --store "<prepared HS-Stroke store>" --out units/copies
python -m eeg_label_auditing recovery --kind copies --units units/copies --out results/copies.json
python -m eeg_label_auditing external-recipe-run --data "<Dreyer2023>/BCI Database/Signals" --eligible eligible.json --out units/external
python -m eeg_label_auditing external-recipe-analyse --units units/external --out results/external.json
python -m eeg_label_auditing label-free --store "<whole-trial covariance store>" --out results/label_free.json
```

## 7. Intervals

```bash
python -m eeg_label_auditing newcombe 5 9 36 33              # both, A only, B only, neither; method 10
python -m eeg_label_auditing newcombe 5 9 36 33 --method 8   # legacy
```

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
| Exact-count flips on a weak leak (cancellation check) | not ported |
| Thinning analyses and fold-coupling controls of the DEAP networks | not ported (exploratory) |
| Neighbour-label and blocked-reference analyses | not ported; one aggregate has no producing script |
| DEAP decomposition and leave-one-trial-out reference (reference dependence) | not ported (GPU, exploratory) |
| Recomputations, decision-flag extraction and ordering audit of the earlier analyses | not ported (audit tooling) |
| Blind-spot duplicates pilot | not ported (exploratory) |
| Pilot aggregate analysis (Lee2019, 14 participants) | refits supported, aggregate analysis not ported |
| Cross-variant decision-flag count of the estimator sensitivity analysis | per-variant outputs supported (`recovery --variant`); the flag table itself is not a command |
| Data-integrity rebuild (window store rebuilt and compared by hash) | `build-store` supported; the hash comparison is not included (it would need identifying trial hashes) |
| HS-Stroke store builder | not ported (built by earlier code of the related study); the copies workflow takes a prepared store (UNIT_LAYOUT.md) |
| Whole-trial 4-s Lee2019 covariance store used by the label-free case | historical builder not included; `label-free` accepts any store with that layout |
| Lee2019 historical store builder differences | `build-store --cohort lee2019` implements the documented recipe; the historical store was built by an earlier script |
| Figures and manuscript tables | drawn in the manuscript repository from the aggregates, not here |
