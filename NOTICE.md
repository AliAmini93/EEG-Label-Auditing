# Notices

## This repository

No project-wide reuse licence is granted; licensing is pending and nothing in this repository makes or implies a reuse
grant (see `README.md`). Applicable upstream software and dataset terms accompany their respective sources.

Unlike the authors' separate `PMIS-EEG` repository, this repository contains no foundation-model code, no pretrained
weights, and no Meta MAE-derived (CC BY-NC 4.0) components.

## Third-party software (not included; installed separately)

| Package | Tested version | Licence (upstream) | Use |
|---|---|---|---|
| NumPy | 1.26.4 | BSD-3-Clause | arrays, linear algebra |
| SciPy | 1.16.0 | BSD-3-Clause | statistics, signal processing |
| scikit-learn | 1.6.1 | BSD-3-Clause | decoders, folds, OAS check |
| PyTorch | 2.9.1 | BSD-3-Clause (BSD-style) | networks (optional) |
| MNE-Python | 1.11.0 | BSD-3-Clause | GDF reading, CSP for the external recipe (optional) |
| pytest | 9.1.1 | MIT | tests |
| matplotlib | 3.10.7 | matplotlib licence (PSF-based) | figures of `make-displays` (optional) |

The external-recipe workflow re-states, step by step, the MNE-Python example `decoding_csp_eeg.py` (MNE-Python
v1.11.0, BSD-3-Clause, copyright the MNE-Python contributors). The example file is not copied here; comments of the
form `Lnn` point to its lines. Users of that workflow should observe the MNE-Python licence.

The convolutional networks follow the published EEGNet-8,2 (Lawhern et al., 2018) and ShallowConvNet (Schirrmeister
et al., 2017) architectures, re-implemented in PyTorch for grouped training; no code of the original implementations is
included.

The figures of `make-displays` use the GNU FreeFont TrueType files (`FreeSans`) installed on the system; no font file
is included (GNU FreeFont: GPL-3.0-or-later with a font exception). The generators under
`src/eeg_label_auditing/displays/generators/` are the authors' own archived scripts (`VENDOR.json`).

## Methods

Paired intervals follow Newcombe RG (1998), *Statistics in Medicine* 17:2635–2650 (methods 8 and 10); Table III of that
article is used as test values. No article text is included.

## Datasets

See `docs/DATA_ACCESS.md`. No dataset is distributed here. `tests/fixtures/paired_contrasts_232.tsv` holds cohort-level
2x2 contingency counts and derived intervals computed from Dreyer et al. (2023, Zenodo 8089820, CC BY 4.0) with no
participant-level records. `build-store --cohort hsstroke` is a clean-room implementation of the documented HS-Stroke
preprocessing and exact-copy deduplication specification (see `PROVENANCE.md`); users remain bound by each dataset's
own terms.
