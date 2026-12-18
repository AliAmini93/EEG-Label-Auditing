"""EEG label auditing: own-label refit audits for data-leakage paths in EEG decoding pipelines.

Library modules: designs (folds, flips, seeded streams), scoring (per-refit statistics and recovery estimators),
stats, newcombe (paired intervals), matched (matched-refit decisions and contrasts), recovery (cohort decision rules),
decoders/spd (classical decoders), networks (grouped EEGNet-8,2 and ShallowConvNet), segment (DEAP protocol),
copies (natural exact copies), windowing/gdf/recipe_adapter and data/ (readers and window stores). Command line: `python -m
eeg_label_auditing --help`. Status and licensing: see README.md and NOTICE.md (no project-wide reuse licence granted).
"""

__version__ = "0.1.0.dev0"
