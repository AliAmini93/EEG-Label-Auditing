# Stores and units

## Window stores (`build-store`)

| File | Content |
|---|---|
| `meta.npz` | row-aligned int arrays `participant`, `run`, `pos` (cue position in the run), `label` (1, 2), `onset` |
| `covs.npy` | (rows, 5, C, C) OAS covariances of the five 2-s windows of each trial (0, 0.5, 1, 1.5, 2 s after the cue) |
| `eeg.npy` | (rows, 5, C, 256) the same windows as EEG at 128 Hz for the networks |
| `parts/` | one file per participant (intermediate; the store is assembled from them) |
| `BUILD_RECEIPT.json` | counts and compute time |

Other stores:

* `refits-copies` (natural exact copies; built by `build-store --cohort hsstroke`):
  * `instances.npz`, row-aligned: `participant`; `label` in {1, 2}; `waveform`, the global index of the row's
    waveform (rows with byte-identical signals share it; copies of one waveform must carry the same label); plus
    `session`, `file_run`, `idx_in_file`, `canonical` and `b_trial_id`;
  * `covs.npy`, **not row-aligned**: shape (n_waveforms, C, C), one 8-30 Hz covariance per distinct waveform, indexed
    by the global waveform index (`covs[waveform[row]]` is the covariance of a row). A row-aligned file would be
    indexed wrongly without an error, so check the shape before running;
  * `eeg.npy`, **not row-aligned**: shape (n_waveforms, C, 512) float32, 4-40 Hz decimated to 128 Hz;
  * `distinct.npz`: waveform-aligned `participant`, `session`, `origin_run`, `label`, `multiplicity` (plus `v3_idx`
    when `--v3` is supplied). Trial-waveform SHA-256 hashes and source participant strings are omitted from default
    outputs; `--write-private-hashes` stores hashes inside `distinct.npz` (mode `0600`; keep strictly outside version
    control).
* `label-free`: `meta.npz` (`participant` or `subject`, `label`, `session`) and `covs.npy` with one covariance per
  trial (row-aligned).

## Units

One `unit_NNN.npz` per participant (NNN = participant number), written atomically (an interrupted write leaves a
hidden `.unit_NNN.partial.npz`, which the analyses ignore). Each output folder also holds:

* `RUN_PARAMS.json` (refit commands): the parameters of its units; a re-run with other parameters is refused;
* receipts with counts and compute time: `RUN_RECEIPT.json` (refits-classical, refits-lowdose),
  `RUN_RECEIPT_shard<i>of<n>.json` (refits-network), `RUN_RECEIPT_<arms>_shard<i>of<n>_<time>.json` (matched-network),
  `RUN_RECEIPT_<time>.json` (refits-deap, refits-copies, matched-classical, external-recipe-run).

Each unit holds the true labels and the flip design it was built with, so the analyses never re-derive them. The
keys below vary by workflow:

| Key | Meaning |
|---|---|
| `y` | true label per trial (0, 1) |
| `rec_run` | recording-run index per trial |
| `flip` | (refits, trials) bool: trials whose label was flipped in each refit; row 0 is the unmodified refit |
| `dose` | (refits,) flip probability of each refit (0 for refit 0) |
| `<route>__trial`, `<route>__fold` | trial index and fold of every scored row of the route (G500, W500, ..., Sin, Sout) |
| `<route>__<decoder>__pred`, `__score` | (refits, rows) prediction and decision score of every refit |
| `<route>__<net>__predep` | held-out prediction of every row at every training epoch, shape (epochs, refits, rows) bit-packed along rows (networks, read-out trainer) |
| `<route>__<net>__fitfinal` | bit-packed final-epoch prediction of every row by each (fold, refit) model, shape (refits, folds, rows) before packing (networks, read-out trainer) |
| `<route>__<net>__score_eNN` | decision scores at epoch NN (networks, float16) |
| `score_epochs` | epochs at which the read-outs were taken (refits-network) |
| `irl_flip`, `perm_z` | matched audit arms: IRL flip rows and PERM-F permuted labels |
| `irl__...`, `permf__...`, `permrf__...`, `parity__...` | predictions of the matched arms and of the parity refits; `permrf_fold__<route>` recomputed folds |
| `ld_flip`, `run_names` | matched-network: LD flip rows and the name of every refit row (JSON) |
| `flip__row`, `flip__waveform`, `wave`, `copies_of_row` | natural-copies units: the two flip units, the waveform of every row and its number of copies; predictions `HR|HG__row|waveform__<decoder>__pred` (no `flip` or `__trial` keys) |
| `A_*`, `B_*`, `cross_val_score_run0`, `adapter_equals_cross_val_score` | external-recipe units: as-is (A) and injected-control (B) pipelines, and the recipe's own cross-validation score |
| `__meta__` | JSON string: parameters (completion check) and compute time (matched-classical, matched-network, external-recipe-run) |

`rec_run` is absent from DEAP and natural-copies units.

Predictions are always scored later against the true label `y` (`scoring.unit_scores`); a unit never stores a score
against the assigned label.

Units are participant-level files. Keep them private when the source data are restricted; publish only the cohort
aggregates written by the analysis commands.
