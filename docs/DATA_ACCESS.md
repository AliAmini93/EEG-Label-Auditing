# Data access

No EEG dataset is distributed with this repository. Obtain each dataset directly from its provider under the provider's
terms, and keep all raw files, window stores, per-participant units, and analysis outputs outside the repository
(`.gitignore` excludes common local directories and data extensions).

## Datasets and verified historical versions

| Dataset | Paper use | Provider record / article DOI | Historical version used | Terms (verify with provider before use) |
|---|---|---|---|---|
| **Dreyer2023** — Dreyer et al. (2023), motor imagery database with users' profiles | matched-refit comparison, classical/network/low-dose refits, external recipe, raw/unit integrity (`n = 83` eligible of 86) | Dataset: [Zenodo 8089820](https://zenodo.org/records/8089820) (`doi:10.5281/zenodo.8089820`). Article: [doi:10.1038/s41597-023-02445-z](https://doi.org/10.1038/s41597-023-02445-z) | Zenodo record 8089820 (producer GDF release) | Creative Commons Attribution 4.0 (CC BY 4.0) |
| **Lee2019 (OpenBMI)** — Lee et al. (2019), motor imagery EEG | pilot (`n = 14`), confirmatory (`n = 40`), full-cohort (`n = 54`) classical/network/low-dose refits, label-free case | Dataset: [GigaDB 100542](https://gigadb.org/dataset/100542) (`doi:10.5524/100542`). Article: [doi:10.1093/gigascience/giz002](https://doi.org/10.1093/gigascience/giz002) | GigaDB dataset 100542 (108 motor-imagery MAT files) | CC0 1.0 |
| **DEAP** — Koelstra et al. (2012), emotion-analysis database | segment-level band-power and network audits, decomposition and LOTO reference (`n = 32`) | Article & distribution details: [doi:10.1109/T-AFFC.2011.15](https://doi.org/10.1109/T-AFFC.2011.15) (request official release from the DEAP authors) | `data_preprocessed_python` (`s01.dat`–`s32.dat`) | Signed end-user licence agreement (EULA) from the DEAP authors; **not redistributable** |
| **HS-Stroke** — Lu et al. (2026), upper-limb motor imagery of chronic stroke patients | natural exact copies (`n = 14`, 278 sessions, 57,902 rows, 23,382 distinct waveforms) | Dataset v1: [doi:10.6084/m9.figshare.30747806.v1](https://doi.org/10.6084/m9.figshare.30747806.v1) ([Figshare API v1](https://api.figshare.com/v2/articles/30747806/versions/1), [v3](https://api.figshare.com/v2/articles/30747806/versions/3)). Article: [doi:10.1038/s41597-026-07742-x](https://doi.org/10.1038/s41597-026-07742-x) | Figshare 30747806 **v1** `sourcedata.zip` (file `60064148`, MD5 `d5a6c27706356cc9f6f68eec22cd4821`); optional **v3** (file `66772196`, MD5 `a079fa4a6f3073e0ebb92102ade23731`) for cross-release checks | CC BY 4.0 (as listed on Figshare; check provider record before use) |

## Expected local input layouts

Place extracted datasets in a local workspace outside the repository (e.g. `../datasets/`) and pass relative or
user-supplied paths to the CLI:

* **Dreyer2023** (`--data <path>`): the `BCI Database/Signals` directory containing
  `DATA {A,B,C}/<group><n>/<group><n>_R<k>_{acquisition|onlineT}.gdf` (6 runs per participant; 86 participants with
  all 6 runs; `eligibility` selects the 83 eligible participants). Used by `eligibility`, `build-store --cohort dreyer2023`,
  `integrity-raw`, and `external-recipe-run`.
* **Lee2019** (`--data <path>`): a directory containing the 108 per-session MATLAB files
  `sess01_subjNN_EEG_MI.mat` and `sess02_subjNN_EEG_MI.mat` (`NN = 01..54`). Used by `build-store --cohort lee2019`
  (add `--recipe historical` to write the archived `c3/` 4-s and `c4/` six-window stores).
* **DEAP** (`--data <path>`): the `data_preprocessed_python` directory containing `s01.dat` through `s32.dat`. The
  reader uses a restricted unpickler (`data/deap.py`) that allows NumPy array reconstruction only. Used by
  `refits-deap`, `deap-decompose-run`, and `deap-loto-run`.
* **HS-Stroke** (`--data <v1_sourcedata> [--v3 <v3_sourcedata>]`): the extracted Figshare v1 `sourcedata` tree with
  `sub-*/ses-*/eeg/*run-<k>_eeg.mat` files containing `EEGdata`, `EEGdatalabel`, and `configuration_channel`. Pass
  `--v3` with the extracted corrected v3 `sourcedata` tree for cross-release trial matching. Used by
  `build-store --cohort hsstroke` (see `docs/UNIT_LAYOUT.md`). Version 1 is required because later releases removed the
  natural cross-run duplicate trials studied here.

## External inputs for manuscript display regeneration

`make-displays` and `verify-inline-tables` require external cohort-level aggregates and manuscript `.tex` files whose
relative paths and SHA-256 digests are listed in `src/eeg_label_auditing/displays/manifest.json` (and
`displays/inline_tables.json`). None of those files is distributed in this repository. See
`docs/WORKFLOWS.md` section 9 for the exact scope and which intermediate files cannot be produced from scratch by the
experimental commands alone.
