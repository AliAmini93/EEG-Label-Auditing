# Declared specifications

These are specifications the reported analyses depend on. They are stated here so that a reader does not have to
infer them from the code. None of them is a new method.

| Item | Specification | Code |
|---|---|---|
| TS+SVM | RBF-kernel SVC: `C = 1.0`, `gamma = "scale"` | `decoders.py` (`SVC(C=1.0, kernel="rbf", gamma="scale")`) |
| Sin / Sout | TS+LR with supervised selection of 20 of 210 tangent features: Sin inside each training fold, Sout once on all trials and labels. In both, the tangent reference is the label-free Karcher mean of all windows, test windows included, and both use the same folds. Sin therefore reads test signals but no test label. | `decoders.py`, `designs.py` (`SELECT_K`, `REFERENCE_OF`) |
| S / S∅ (networks) | Both come from the same trained G500 models. S: epoch chosen per fold by test accuracy. S∅: for each test trial, epoch chosen on the fold's other held-out trials, own trial left out. S∅ is a comparator, not a trial-grouped reference. | `recovery.select_epochs`, `matched_analyse.network_participant` |
| Label-use check (A4b) | A declared route specification, not a measurement. Labels enter Sout (selection on all labels), S (epoch on test labels) and S∅ (epoch on other test labels). G500/W500/G2000/N2000 and Sin use none at test time. | `matched_analyse.structural` |
| DEAP networks | Per-channel z-score over the whole recording, all trials and time points, before segmentation (label-free). Band-power decoders are standardised with training-fold statistics. | `segment.py` (`network_unit`, band-power folds) |
| DEAP group padding | The grouped trainer needs equal lengths, so the training and test rows of each model are padded by re-drawing rows from the same set with a seeded generator (`default_rng([PAD_STREAM, participant, code, group])`). On the 32 archived decomposition units, the padded training size is 1920 for DW arms and 1920 or 1980 (stage maximum) for DG arms (owner manuscript item). | `segment.py` (`_pad`) |
| External recipe | 83 eligible participants (86 would have six runs; an explicit cohort is required). 10 shuffle splits of test size 0.2 with seed 42, so 27 of 240 trials per participant are never tested (the same in every run). The failure rule was adopted after the first failed fit and before any outcome was read. | `workflows/external_recipe.py` |
| Paired intervals | Newcombe (1998) method 10 is the default. Method 8 (uncorrected phi) is available only to reproduce the legacy intervals of the first analysis. | `newcombe.py`, `matched.paired` |
| Interval contradiction | Per-study rules. Path A for network studies: Holm over the decoders of one route and both sides (within a study subset), p < 0.05. Path B for DEAP, HS-Stroke and low dose: the smaller one-sided p < 0.025. A uniform Path A or B is a sensitivity analysis (`interval-rules`); under uniform Path A only DEAP arousal band-power 5-NN changes (0.01038 × 6 = 0.0623). | `interval_rules.py`, `recovery.leaky_cell` |
| Evaluation weights | Rows weight equally in the reported HS-Stroke cells (copies count once per row). `waveform-weighting` weights distinct waveforms equally (RA-3). The waveform-flip cells are a different intervention from the row-flip cells and are never pooled with them as evidence. The RA-2 sensitivity also reports, as in the archived RA-2, one Holm family over both kinds of HS-Stroke cell (a multiplicity variant only). | `ra.waveform_participant` |
| Zero variance | A matched-refit decision is undefined when the k refit statistics have zero variance. In the archived census this happened only at k = 2 (105 cells, 207 participant cells) and never in a recovery cell. The census (`--census`) also reports empty-arm refits and the 0 versus 1e-12 tolerance separately. | `stats.run_test`, `matched.decide`, `ra.census_*` |
| Guard | A reference cell fails its guard if the Clopper–Pearson lower bound of its false-rejection share is > 0.05 or if its null-mean 95 % t interval excludes 0. At n = 83 the CP lower bound passes 0.05 from 9 false rejections. | `matched.guard` |
| Classification | When the Holm-adjusted p < 0.05, only the guard on the side that detects more counts. Otherwise the result is "no material difference" if the interval lies inside ±0.10, else "unresolved". | `matched.classify` |
| Nesting | The E* inventory has 64 rows: 58 distinct cells plus 6 nested Lee2019 rows (40 of 54 participants). Nested rows are never counted as independent evidence. | `ra.inventory` |

Centred quantities are never clamped (for example mu1 > 1 is kept). Algorithm 2 precedence and the randomisation
unit are unchanged.
