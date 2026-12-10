# Notices

## This repository

Licensing is pending: no licence has been chosen and no licence grant is made or implied (README.md).

## Third-party software (not included; installed separately)

| Package | Tested version | Licence (upstream) | Use |
|---|---|---|---|
| NumPy | 1.26.4 | BSD-3-Clause | arrays, linear algebra |
| SciPy | 1.16.0 | BSD-3-Clause | statistics, signal processing |
| scikit-learn | 1.6.1 | BSD-3-Clause | decoders, folds, OAS check |
| PyTorch | 2.9.1 | BSD-3-Clause (BSD-style) | networks (optional) |
| MNE-Python | 1.11.0 | BSD-3-Clause | GDF reading, CSP for the external recipe (optional) |
| pytest | 9.1.1 | MIT | tests |

The external-recipe workflow re-states, step by step, the MNE-Python example `decoding_csp_eeg.py` (MNE-Python
v1.11.0, BSD-3-Clause, copyright the MNE-Python contributors). The example file is not copied here; comments of the
form `Lnn` point to its lines. Users of that workflow should observe the MNE-Python licence.

The convolutional networks follow the published EEGNet-8,2 (Lawhern et al., 2018) and ShallowConvNet (Schirrmeister
et al., 2017) architectures, re-implemented for grouped training; no code of the original implementations is included.

## Methods

Paired intervals follow Newcombe RG (1998), Statistics in Medicine 17:2635-2650 (methods 8 and 10); Table III of that
article is used as test values. No article text is included.

## Datasets

See docs/DATA_ACCESS.md. None is included.
