# EEG label auditing

Code for own-label refit audits of EEG decoding pipelines. The audits test whether a pipeline's prediction for a
held-out unit depends on the label assigned to that same unit (own-label dependence). A leakage route, for example
samples shared between training and test windows, can create such dependence; a rejection does not by itself
identify the route or measure score inflation. Recovery estimators then try to estimate, from the same refits, the
score of a specified reference pipeline (not a leak-free or generalisation accuracy).

**Status: private, pre-publication.** This repository has no public release, no DOI and no
licence yet (see [Licensing](#licensing)).

## What is here

| Part | Content |
|---|---|
| `src/eeg_label_auditing/` | library: designs (folds, flips, seeded streams), scoring, recovery estimators (E\*, MIX, L0/U0), matched-refit decisions (LD, IRL, PERM-F, PERM-RF, HTc), Newcombe paired intervals, classical decoders, grouped EEGNet-8,2 / ShallowConvNet, dataset readers and window stores |
| `src/eeg_label_auditing/workflows/` | 32 command-line workflows (`python -m eeg_label_auditing --help`): data and stores, integrity comparison, refits, analyses, exploratory checks, post-outcome sensitivity analyses, numerical diagnostics, regeneration of the manuscript's figures and tables |
| `src/eeg_label_auditing/displays/` | the archived figure and table generators of the manuscript (vendored with their provenance, `VENDOR.json`), the SHA-256 manifest of their cohort-level inputs and the declared post-generation table edits |
| `configs/analysis_runs.json` | parameters of the analysis runs reported in the manuscript, per analysis (network runs: `numerics: historical`) |
| `docs/` | [WORKFLOWS.md](docs/WORKFLOWS.md) (command order per analysis, glossary, unsupported parts), [SPECIFICATIONS.md](docs/SPECIFICATIONS.md) (declared specifications the analyses depend on), [NUMERICS.md](docs/NUMERICS.md) (numerical profiles of network training), [UNIT_LAYOUT.md](docs/UNIT_LAYOUT.md), [DATA_ACCESS.md](docs/DATA_ACCESS.md) |
| `tests/` | unit tests, command-line tests, synthetic end-to-end tests, published worked examples and regression pins against a cohort-level fixture (CPU) |
| `PROVENANCE.md` | where the code comes from and how it was checked against the original analysis code |
| `NOTICE.md` | third-party software and datasets |

No data, model weights or participant-level results are included, and no third-party article text.
`tests/fixtures/paired_contrasts_232.tsv` holds cohort-level counts of the reported matched-refit comparison (see
PROVENANCE.md).

## Requirements

Python 3.11 with the packages in `requirements.txt` (tested versions). PyTorch is needed only for the network
workflows, MNE-Python only for the Dreyer2023 GDF reader and the external-recipe workflow, and matplotlib only for
`make-displays`. Nothing needs to be installed from this repository: run it from the checkout with
`PYTHONPATH=src`. `pyproject.toml` records the package metadata; no build or installation from it has been tested.

```bash
cd EEG-Label-Auditing
export PYTHONPATH="$PWD/src"
python -m eeg_label_auditing --help
python -m pytest -q tests                                  # about 1 min on CPU
python -m eeg_label_auditing synthetic-demo --out "demo output"
```

The command line sets one BLAS thread per process. The classical, DEAP band-power and external-recipe refit commands
parallelise over participants (`--workers`); the network commands run one participant at a time (`--shard i/n`
splits participants across processes). Refit commands record their parameters in `RUN_PARAMS.json` in the output
folder and refuse to add units built with other parameters.

## Synthetic results versus reported results

`synthetic-demo` and the tests run on **synthetic data**, with two exceptions. Numbers from the demonstration and
from the synthetic tests are never results of the study. The exceptions: `tests/test_newcombe.py` checks the
paired interval against the published worked examples of Newcombe (1998, Table III), and the regression fixture
`tests/fixtures/paired_contrasts_232.tsv` holds cohort-level aggregates of the reported matched-refit comparison
(counts of flagged participants, interval limits, Holm p values, guard results and classifications; no
participant-level values), to which `tests/test_paired_contrasts.py` pins the paired-interval code. These pins
check agreement with the original analysis arithmetic; they are not an independent validation and do not
reproduce the study (PROVENANCE.md).

The reported results come from the workflows in [docs/WORKFLOWS.md](docs/WORKFLOWS.md), run on the datasets in
[docs/DATA_ACCESS.md](docs/DATA_ACCESS.md) with the parameters in `configs/analysis_runs.json`.

Network predictions depend on the device, the library versions, the numerical profile and the grouping of models
into training blocks. Re-running the network workflows therefore reproduces the protocol, but not necessarily
bit-identical predictions. `--numerics historical` reproduces the library defaults of the archived runs (which were
not deterministic); `deterministic_fp32` is the proposed default for new training, pending the owners' decision
(docs/NUMERICS.md).
From the same prediction units, the analysis workflows reproduced the original aggregates: exactly for the
matched-refit and external-recipe analyses, and to within 1e-9 for the recovery analyses (PROVENANCE.md).

## Figures and tables of the manuscript

`make-displays --archive <research archive> --out <folder>` regenerates the six figures and the main and
supplementary tables of the manuscript from the archived cohort-level aggregates. It reads only the files listed in
`src/eeg_label_auditing/displays/manifest.json` and checks their SHA-256. Every output is read back against its archived copy:
tables and plotted data must be byte-equal. Figure files are compared byte for byte, but a difference fails the run
only with `--strict`, because figure bytes depend on the matplotlib version and the fonts. With
`--manuscript-readback`, any failed numerical check of the manuscript text fails the run. Tables typed by hand in
the manuscript source are not generated. The research archive itself is private.

## Post-outcome sensitivity analyses

The analyses RA-1 to RA-7, the cross-variant decision-flag count and the label-sequence recipe were defined after the
outcomes were known. They are options and separate commands; the defaults of every command reproduce the reported
analyses (docs/WORKFLOWS.md, sections 8 and 10).

## Paired intervals

Paired differences of detection rates use the Newcombe (1998) method-10 interval (continuity-corrected phi) by
default. Method 8 (uncorrected phi) is available only as a labelled legacy option (`--newcombe-method 8`,
`newcombe --method 8`), to reproduce the first version of the analysis. That version's helper described itself as
method 10 but computed method 8. On the 232 paired intervals of the reported comparison, the correction widens 76
intervals and changes no classification (`tests/test_paired_contrasts.py`).

## Limitations

* Some reported analyses are not supported here (listed in [docs/WORKFLOWS.md](docs/WORKFLOWS.md#unsupported-parts)).
* Several sensitivity commands (RA-3 to RA-6, the ARMS_C side of the decision-flag count) were tested on synthetic
  units only; their real-data inputs are participant-level units that are not part of this package.
* The checks against the original analysis code were made by the authors with AI assistance. They are not an
  independent reproduction, and no independent code review has taken place.
* The fitting stages (decoder and network training) were not re-run on real data for this package (PROVENANCE.md).
* No dataset is distributed here. DEAP requires its own end-user licence agreement. The HS-Stroke store builder is
  not included: the natural-copies workflow takes a prepared store.

## Licensing

Licensing of this code is **pending**. This repository does not carry a licence yet, and its contents make or imply
no licence grant. Third-party software and datasets keep their own licences (NOTICE.md).

## Citation

Citation details are pending; there is no DOI or published article yet. `CITATION.cff` holds the software
metadata only.
