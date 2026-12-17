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
| `src/eeg_label_auditing/workflows/` | 44 command-line workflows (`python -m eeg_label_auditing --help`): data and stores (including HS-Stroke), integrity (raw digests, unit-stream re-derivation, store comparison), refits, analyses, exploratory checks (DEAP decomposition/LOTO, thinning, C2S fold coupling, neighbour/blocked/sequence), post-outcome sensitivity analyses, numerical diagnostics and orchestration, regeneration of figures/tables and inline-table verification |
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
`make-displays` (and `verify-inline-tables` reads the cohort JSONs and manuscript `.tex` without editing them). Nothing needs to be installed from this repository: run it from the checkout with
`PYTHONPATH=src`. Offline wheel and source-distribution builds from `pyproject.toml` are verified with
`setuptools.build_meta` (e.g. `python -c "import setuptools.build_meta as m; m.build_wheel('dist')"` and
`m.build_sdist('dist')`, without installing or fetching dependencies; inspect and test from an extracted wheel via
`PYTHONPATH`).

```bash
cd EEG-Label-Auditing
export PYTHONPATH="$PWD/src"
python -m eeg_label_auditing --help
python -m pytest -q tests                                  # about 1 min on CPU
python -m eeg_label_auditing synthetic-demo --out "demo output"
```

### Offline packaging and troubleshooting

```bash
# Build wheel and sdist offline without installing or fetching dependencies
python -c "import setuptools.build_meta as m; m.build_wheel('/path/to/dist'); m.build_sdist('/path/to/dist')"
```

Common issues:
* **`--device cuda` fails (exit 4):** no CUDA GPU is visible (explicit requests never fall back to CPU; use `--device cpu` or `--device auto`).
* **Parameter mismatch (exit 1):** an output folder holds `RUN_PARAMS.json` or completed units written with different parameters; point `--out` to a new empty folder instead of mixing profiles.
* **Missing display inputs (exit 3):** `make-displays` lists every missing relative path from `displays/manifest.json`; supply either a full research archive (`--archive`) or a local directory holding those files (`--inputs-dir`).
* **Matplotlib font/cache warnings:** set `MPLCONFIGDIR` to a writable directory; figure byte equality additionally requires matplotlib `3.10.7` and the GNU FreeFont TrueType files.
* **PyTorch allocator warning:** on PyTorch `2.9.1+cu128`, prefer `PYTORCH_ALLOC_CONF` over the deprecated `PYTORCH_CUDA_ALLOC_CONF` (both are recorded in receipts; `docs/NUMERICS.md`).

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
From the same prediction units and historical CPU stores, the analysis and CPU-rerun workflows reproduced the
archived aggregates on the locally mounted datasets: exact (`0.0`) for matched-refit (27,905 leaves), external-recipe
(145 leaves), label-free (23 leaves), RA-1/RA-3/RA-5/RA-6, R0 replay (180 rows), DEAP decomposition/LOTO (404/114
leaves), and E2 decision flags (98/98 mounted recovery flags), and within `<= 4.55e-13` for recovery (9/10 mounted
studies), F4 cancellation CPU reruns (`<= 6.94e-18`), blocked reference (`<= 1.11e-16`), neighbour labels
(`<= 1.39e-17`), pilot (`<= 4.44e-16`), and thinning/C2S (`<= 1.11e-16`). See PROVENANCE.md for exact scope, counts,
and the unmounted subsets.

## Figures and tables of the manuscript

`make-displays --archive <research archive> --out <folder>` (or `--inputs-dir <local inputs folder>` with no full
research checkout) regenerates the six figures and the sixteen generated main and supplementary tables of the manuscript
from the cohort-level aggregates. It reads only the files listed in `src/eeg_label_auditing/displays/manifest.json`
(29 display inputs, 1 reference table copy, and 17 readback inputs when `--manuscript-readback` is passed) and checks
their SHA-256, listing all missing files together if any are absent. Every output is compared against its archived copy
(or, when archived output files are absent on disk, against the reference SHA-256 recorded in `manifest.json`). The
receipt separates data/table agreement (`data_tables_ok`) from figure byte equality (`figure_bytes_ok`) and rendering
environment pins (`environment_font_ok`, `environment_matplotlib_matches_pin`). Tables and plotted data must be
byte-equal; a figure byte difference fails the run only with `--strict`, because figure bytes depend on the matplotlib
version and the fonts. With `--manuscript-readback`, any failed numerical check of the manuscript text fails the run.
The two hand-typed inline tables (`tab:motivation` and `tab:status`) are not regenerated; `verify-inline-tables` checks
their 24 numeric and status entries against `displays/inline_tables.json` and the pinned manuscript `.tex` files without
editing the manuscript. Shipping the cohort-level aggregates as package fixtures remains an open owner decision (OD-4);
the repository ships none of them.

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

* Remaining unsupported parts are listed in [docs/WORKFLOWS.md](docs/WORKFLOWS.md#unsupported-parts).
* The planned `recovery --interval-rule` and `recovery --weighting waveform` flags are implemented as the separate
  commands `interval-rules` and `waveform-weighting` (see [docs/WORKFLOWS.md](docs/WORKFLOWS.md)); defaults on
  `recovery` are unchanged.
* Real-data unit/store parity has been checked on the locally accessible private stores for the ported analyses
  (PROVENANCE.md). One of the ten recovery studies (`R19A_lee2019`, including two of nine neighbour-label directories)
  and the 1,660 real-data rerun units of the R24D-1 v2 numerical campaign were outside the mounted local verification
  environment, and DEAP raw-data training execution requires an EULA-covered local copy; those subsets remain unverified
  by this package directly.
* The checks against the original analysis code were made by the authors with AI assistance. In the R24D-4B completion
  pass, the Planner and Executor roles shared the same model and effort setting in one unified session; this is not an
  independent or human code review, and no independent scientific reproduction has taken place.
* Historical GPU network training jobs were not re-run on real data in blanket form; network predictions depend on
  device, library versions, numerical profile and group layout (docs/NUMERICS.md).
* No dataset is distributed here. DEAP requires its own end-user licence agreement. The HS-Stroke store builder
  (`build-store --cohort hsstroke`) reads user-obtained Figshare archives locally.

## Licensing

Licensing of this code is **pending**. This repository does not carry a licence yet, and its contents make or imply
no licence grant. Third-party software and datasets keep their own licences (NOTICE.md).

## Citation

Citation details are pending; there is no DOI or published article yet. `CITATION.cff` holds the software
metadata only.
