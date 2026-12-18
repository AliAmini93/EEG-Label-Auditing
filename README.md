# EEG label auditing

Experimental code for own-label refit audits of EEG decoding pipelines, accompanying the ELPA manuscript. The audits
test whether a pipeline's prediction for a held-out unit depends on the label assigned to that same unit (own-label
dependence). A leakage route, for example samples shared between training and test windows, can create such dependence;
a rejection does not by itself identify the route or measure score inflation. Recovery estimators then try to estimate,
from the same refits, the score of a specified reference pipeline (not a leak-free or generalisation accuracy).

This release accompanies the study with no DOI or published article yet, and no project-wide reuse licence is granted
(see [Licensing](#licensing) and [Citation](#citation)). Obtain the original datasets from their providers under their
own terms ([Data access](docs/DATA_ACCESS.md)).

## What is here

| Part | Content |
|---|---|
| `src/eeg_label_auditing/` | library: designs (folds, flips, seeded streams), scoring, recovery estimators (`E*`, `MIX`, `L0`/`U0`), matched-refit decisions (`LD`, `IRL`, `PERM-F`, `PERM-RF`, `HTc`), Newcombe paired intervals, classical decoders, grouped EEGNet-8,2 / ShallowConvNet, dataset readers and window stores |
| `src/eeg_label_auditing/workflows/` | 44 command-line workflows (`python -m eeg_label_auditing --help`): data and stores (Dreyer2023, Lee2019, HS-Stroke), integrity checks, refits, recovery and matched-refit analyses, DEAP decomposition/LOTO, thinning and fold-coupling, neighbour/blocked/sequence checks, post-outcome sensitivity analyses, numerical diagnostics, and figure/table regeneration |
| `src/eeg_label_auditing/displays/` | vendored figure and table generators of the manuscript (`VENDOR.json`), SHA-256 manifest of their external cohort-level inputs (`manifest.json`), declared post-generation table edits (`post_edits.json`), and inline-table check definitions (`inline_tables.json`) |
| `configs/analysis_runs.json` | reference parameters of the reported analysis runs (network runs: `numerics: historical`) |
| `docs/` | [WORKFLOWS.md](docs/WORKFLOWS.md) (dataset-to-output map, command order, glossary, scope), [DATA_ACCESS.md](docs/DATA_ACCESS.md) (provider links, versions, local layout), [SPECIFICATIONS.md](docs/SPECIFICATIONS.md), [NUMERICS.md](docs/NUMERICS.md), [UNIT_LAYOUT.md](docs/UNIT_LAYOUT.md) |
| `tests/` | unit tests, CLI tests, synthetic end-to-end tests, Newcombe (1998) worked examples, and a cohort-level regression fixture (CPU) |
| `PROVENANCE.md` | code origin, porting changes, and verification scope |
| `NOTICE.md` | third-party software, method, and dataset notices |

No EEG recordings, model weights, checkpoints, or participant-level results are included.
`tests/fixtures/paired_contrasts_232.tsv` holds cohort-level 2x2 counts (`n = 83`, Dreyer2023, CC BY 4.0) of the
reported matched-refit comparison (see [PROVENANCE.md](PROVENANCE.md)).

## Requirements and quick start

Use Linux and Python 3.11 with the tested package versions in `requirements.txt`. PyTorch is needed only for network
workflows, MNE-Python only for Dreyer2023 GDF reading and `external-recipe-run`, and matplotlib only for
`make-displays`. Nothing needs to be installed from this repository: run directly from a clean checkout with
`PYTHONPATH=src`.

```bash
cd EEG-Label-Auditing
export PYTHONPATH="$PWD/src"
python -m eeg_label_auditing --help
python -m pytest -q tests                                  # about 2-3 min on CPU
python -m eeg_label_auditing synthetic-demo --out "demo output"
```

To build a wheel and source distribution offline without fetching dependencies:

```bash
python -c "import setuptools.build_meta as m; m.build_wheel('/path/to/dist'); m.build_sdist('/path/to/dist')"
```

Common issues:
* **`--device cuda` fails (exit 4):** no CUDA GPU is visible (explicit requests never fall back to CPU; use `--device cpu` or `--device auto`).
* **Parameter mismatch (exit 1):** an output folder already holds `RUN_PARAMS.json` or completed units written with different parameters; point `--out` to a new empty folder instead of mixing profiles.
* **Missing display inputs (exit 3):** `make-displays` lists missing relative paths from `displays/manifest.json`; supply an external directory holding those pinned files (`--inputs-dir` or `--archive`).
* **Matplotlib font/cache warnings:** set `MPLCONFIGDIR` to a writable directory; figure byte equality additionally requires matplotlib `3.10.7` and the GNU FreeFont TrueType files.
* **PyTorch allocator warning:** on PyTorch `2.9.1+cu128`, prefer `PYTORCH_ALLOC_CONF` over the deprecated `PYTORCH_CUDA_ALLOC_CONF` (both are recorded in receipts; [docs/NUMERICS.md](docs/NUMERICS.md)).

The CLI sets one BLAS thread per process. Classical, DEAP band-power, and external-recipe refit commands parallelise
over participants (`--workers`); network commands run one participant at a time (`--shard i/n` splits participants
across processes). Refit commands record parameters in `RUN_PARAMS.json` and refuse to mix parameters in one folder.

## Synthetic results versus reported results

`synthetic-demo` and `tests/` run on **synthetic data**, with two exceptions: `tests/test_newcombe.py` checks Newcombe
(1998, Table III), and `tests/test_paired_contrasts.py` pins the paired-interval arithmetic to the 232 cohort-level rows
in `tests/fixtures/paired_contrasts_232.tsv`. Numbers from `synthetic-demo` are never results of the study.

The reported results come from the workflows in [docs/WORKFLOWS.md](docs/WORKFLOWS.md), run on the datasets in
[docs/DATA_ACCESS.md](docs/DATA_ACCESS.md) with the parameters in `configs/analysis_runs.json`.

Network predictions depend on device, library versions, numerical profile, and model grouping (`--max-group`).
Re-running network workflows reproduces the protocol, not necessarily bit-identical legacy predictions.
`--numerics historical` matches the non-deterministic library defaults of the archived runs; `deterministic_fp32` is
the proposed default for new training ([docs/NUMERICS.md](docs/NUMERICS.md)).

Verification in the authors' private environment checked exact or floating-point parity against the archived aggregates
across all 10/10 recovery studies, matched-refit analyses, sensitivity analyses, all 9/9 neighbour-label directories,
8/8 thinning/fold-coupling unit sets, DEAP decomposition/LOTO analyses, full CPU reruns (F4 cancellation, blocked
reference, label-free), raw-data store rebuilds (Lee2019 historical `c3`/`c4` and HS-Stroke `v1`/`v3`, bitwise exact),
and Dreyer2023 raw/unit integrity checks. Historical GPU network training jobs were not re-run in blanket form; the
1,660 saved numerical-diagnostic rerun units and raw EULA-covered DEAP files were outside the local verification
environment (DEAP trainers were exercised end to end on synthetic inputs). Exact scope, counts, and caveats are in
[PROVENANCE.md](PROVENANCE.md).

## Figures and tables of the manuscript

`make-displays --inputs-dir <folder> --out <out>` (or `--archive <archive root>`) regenerates the 6 figures (18 files)
and 16 generated manuscript tables from the external pinned cohort-level inputs listed in
`src/eeg_label_auditing/displays/manifest.json` (none of which are shipped in this repository). Several of those inputs
are intermediate tables and `.tex` files from the private publication archive rather than direct outputs of the
experimental commands, so `make-displays` and `verify-inline-tables` do **not** run standalone from scratch without
supplying those external files; see [docs/WORKFLOWS.md](docs/WORKFLOWS.md#9-figures-and-tables-of-the-manuscript) for
details.

## Post-outcome sensitivity analyses

The analyses RA-1 to RA-7, the cross-variant decision-flag count (E2), and `label-sequence` were defined after the
outcomes were known. They are opt-in options and separate commands; the defaults of every command reproduce the
reported analyses ([docs/WORKFLOWS.md](docs/WORKFLOWS.md#8-post-outcome-sensitivity-analyses-defaults-leave-every-reported-output-unchanged)).

## Paired intervals

Paired differences of detection rates use the Newcombe (1998) method-10 interval (continuity-corrected phi) by
default. Method 8 (uncorrected phi) is available only as a labelled legacy option (`--newcombe-method 8`,
`newcombe --method 8`), to reproduce the first version of the analysis. That version's helper described itself as
method 10 but computed method 8. On the 232 paired intervals of the reported comparison, the correction widens 76
intervals and changes no classification (`tests/test_paired_contrasts.py`).

## Licensing

No project-wide reuse licence is granted. Licensing of this code is pending, and its contents make or imply no licence
grant. Third-party software and datasets keep their own terms ([NOTICE.md](NOTICE.md),
[docs/DATA_ACCESS.md](docs/DATA_ACCESS.md)).

## Citation

Cite the repository URL (`https://github.com/AliAmini93/EEG-Label-Auditing`) and commit SHA. This code release adds no
result and is separate from the publication of the accompanying article; there is no DOI or published article yet. See
`CITATION.cff` for machine-readable software metadata.
