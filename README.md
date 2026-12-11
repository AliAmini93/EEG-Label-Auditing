# EEG label auditing

Code for own-label refit audits of EEG decoding pipelines. The audits test whether a pipeline's prediction for a
held-out unit depends on the label assigned to that same unit (own-label dependence). A leakage route, for example
samples shared between training and test windows, can create such dependence; a rejection does not by itself
identify the route or measure score inflation. Recovery estimators then try to estimate, from the same refits, the
score of a specified reference pipeline (not a leak-free or generalisation accuracy).

**Status: private, pre-publication; not peer reviewed.** This repository has no public release, no DOI and no
licence yet (see [Licensing](#licensing)).

## What is here

| Part | Content |
|---|---|
| `src/eeg_label_auditing/` | library: designs (folds, flips, seeded streams), scoring, recovery estimators (E\*, MIX, L0/U0), matched-refit decisions (LD, IRL, PERM-F, PERM-RF, HTc), Newcombe paired intervals, classical decoders, grouped EEGNet-8,2 / ShallowConvNet, dataset readers and window stores |
| `src/eeg_label_auditing/workflows/` | 16 command-line workflows (`python -m eeg_label_auditing --help`) |
| `configs/analysis_runs.json` | parameters of the analysis runs reported in the manuscript, per analysis |
| `docs/` | [WORKFLOWS.md](docs/WORKFLOWS.md) (command order per analysis, glossary, unsupported parts), [UNIT_LAYOUT.md](docs/UNIT_LAYOUT.md), [DATA_ACCESS.md](docs/DATA_ACCESS.md) |
| `tests/` | unit tests, command-line tests, synthetic end-to-end tests, published worked examples and regression pins against a cohort-level fixture (CPU) |
| `PROVENANCE.md` | where the code comes from and how it was checked against the original analysis code |
| `NOTICE.md` | third-party software and datasets |

No data, model weights or participant-level results are included, and no third-party article text.
`tests/fixtures/paired_contrasts_232.tsv` holds cohort-level counts of the reported matched-refit comparison (see
PROVENANCE.md).

## Requirements

Python 3.11 with the packages in `requirements.txt` (tested versions). PyTorch is needed only for the network
workflows. MNE-Python is needed only for the Dreyer2023 GDF reader and the external-recipe workflow. Nothing needs to
be installed from this repository: run it from the checkout with `PYTHONPATH=src`.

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

Network predictions depend on the device, the library versions and the grouping of models into training blocks.
Re-running the network workflows therefore reproduces the protocol, but not necessarily bit-identical predictions.
From the same prediction units, the analysis workflows reproduced the original aggregates: exactly for the
matched-refit and external-recipe analyses, and to within 1e-9 for the recovery analyses (PROVENANCE.md).

## Paired intervals

Paired differences of detection rates use the Newcombe (1998) method-10 interval (continuity-corrected phi) by
default. Method 8 (uncorrected phi) is available only as a labelled legacy option (`--newcombe-method 8`,
`newcombe --method 8`), to reproduce the first version of the analysis. That version's helper described itself as
method 10 but computed method 8. On the 232 paired intervals of the reported comparison, the correction widens 76
intervals and changes no classification (`tests/test_paired_contrasts.py`).

## Limitations

* Some reported analyses are not supported here (listed in [docs/WORKFLOWS.md](docs/WORKFLOWS.md#unsupported-parts)).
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
