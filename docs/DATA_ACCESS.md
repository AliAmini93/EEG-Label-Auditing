# Data access

No data are distributed with this code. Obtain each dataset from its provider under the provider's terms.

| Dataset | Used for | Access | Terms (as stated by the provider; check before use) |
|---|---|---|---|
| Dreyer et al. (2023), motor imagery database with users' profiles | matched-refit comparison, classical, network and low-dose refits, external recipe | public repository named in the dataset article (Scientific Data, 2023) | Creative Commons Attribution 4.0 |
| Lee et al. (2019), OpenBMI motor imagery data | classical, network, low-dose refits; label-free case | GigaDB entry named in the dataset article (GigaScience, 2019) | CC0 |
| Koelstra et al. (2012), DEAP | segment-level emotion-recognition case | request from the dataset authors | end-user licence agreement of the DEAP authors; not redistributable |
| Lu et al. (2026), HS-Stroke upper-limb motor imagery of chronic stroke patients | natural exact copies | figshare dataset named in the data article (Scientific Data, 2026), version 1 (plus optional corrected version 3 for cross-release checks) | the dataset's own terms; build with `build-store --cohort hsstroke` (UNIT_LAYOUT.md) |

Folder arguments:

* Dreyer2023: the `BCI Database/Signals` folder with the GDF files (`eligibility`, `build-store`, `external-recipe-run`).
* Lee2019: the folder with the per-session MAT files (`build-store --cohort lee2019`).
* DEAP: the `data_preprocessed_python` folder with `sNN.dat` (`refits-deap`, `deap-decompose-run`, `deap-loto-run`); the reader accepts numpy arrays only.
* HS-Stroke: the extracted version-1 sourcedata tree (`build-store --cohort hsstroke --data <v1_sourcedata> [--v3 <v3_sourcedata>]`), containing participant/session `eeg/*run-<k>_eeg.mat` files with `EEGdata`, `EEGdatalabel` and `configuration_channel`.

Keep raw data, stores and units outside the repository (`.gitignore` excludes common locations and file types).
