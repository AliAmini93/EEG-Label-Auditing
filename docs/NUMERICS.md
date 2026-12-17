# Numerical profiles of network training

Every command that trains a network (`refits-network`, `matched-network`, `refits-deap --decoders networks`,
`numerics-probe`) takes `--numerics` and `--device`. Code: `src/eeg_label_auditing/numerics.py`.

| Flag | `historical` | `deterministic_fp32` |
|---|---|---|
| `torch.use_deterministic_algorithms` | False | True (no warn-only downgrade) |
| `cudnn.deterministic` / `cudnn.benchmark` | False / False | True / False |
| TF32 for convolutions (`cudnn.allow_tf32`) | True (PyTorch default) | False |
| TF32 for matrix products (`matmul.allow_tf32`) | False (PyTorch default) | False |
| float32 matmul precision | highest | highest |
| intra-op CPU threads | not set (recorded) | 1 |
| `CUBLAS_WORKSPACE_CONFIG` | not set (recorded) | `:4096:8`, set before CUDA starts; a run stops if CUDA already started without it |

- `historical` reproduces the library defaults of the archived network refits. Every recipe that reproduces an archived
  run names it (docs/WORKFLOWS.md, configs/analysis_runs.json).
- `deterministic_fp32` is the **proposed** default for new training. Owner decision O4 is still pending, and the profile
  describes no archived job.
- `--device auto` (the default) takes CUDA if it is available and otherwise the CPU, and records the choice and why.
  An explicit `--device cuda` stops if CUDA is unavailable (exit code 4). An explicitly requested device or profile is
  never replaced, and `--max-group` is never reduced silently.
- Resuming a run: `refits-network` and `refits-deap` refuse an output folder written with other parameters. A folder
  written before profiles existed counts as `historical`. `matched-network` keeps completed units only if they were
  written with the same parameters. A different `--max-group` is allowed and recorded per unit. Any other difference
  stops the run, and no unit is retrained silently.
- Each receipt records: the profile, the device choice, the torch/cuDNN/CUDA build, the driver, the device name and
  compute capability, the threads, every flag, the relevant environment variables, and each group layout (sizes, slots,
  SHA-256). It contains no data and no participant.

## What the evidence shows, and its limits

- **Archived runs (historical mode, one GPU).** Two identical reruns of ShallowConvNet disagreed on 0.04–0.29 % of
  held-out predictions. EEGNet repeated bit for bit, but only on the tested routes and seeds.
- **Deterministic profile with TF32 for convolutions.** It departed clearly from both other modes.
- **Real data (Dreyer2023, R24D-1 v2, Option D+).** The deterministic FP32 profile gave bit-identical models across the
  30-model and 55-model group layouts on the tested routes. This is identity across layouts, not an identical
  deterministic repeat on real data.
- **Synthetic data, `numerics-probe` on this machine** (RTX 5090, torch 2.9.1+cu128, cuDNN 91002, driver 580.196.07;
  7 models, 3 epochs):
  - `deterministic_fp32` on CPU and CUDA: every target slot was bit-identical under sibling label, input and
    index-only changes; repeats were identical; the planted cross-slot control was detected.
  - `historical` on CUDA: EEGNet was identical. ShallowConvNet repeats already differed, by up to about 4e-4 in a
    score, so the probe marks its control as not interpretable.
- **Float64 (`tests/test_numerics.py`).** A grouped fit agreed with one-at-a-time fits to within 1e-8.
- **Float32.** The difference between single-model and grouped fits is measured and reported, never asserted to be
  zero. Group shape can change the numerical path.

None of this proves a mechanism, or invariance to the group size, the device, the driver or the library versions.

## Commands

- `numerics-probe` checks whether sibling interventions in one grouped fit reach the target models, on synthetic data.
- `numerics-compare` compares two executions of the same refits. It reports prediction agreement and the execution-noise
  share of the per-refit accuracy: rho, rho_mean and their maximum, with a participant bootstrap (seed 7121306), as in
  the R24D-1 v2 diagnostic. As in that analysis, its `refits` field counts participant × refit values.
- The real-data orchestration of R24D-1 v2 is not a command here; see REMAINING_GAPS in the archive report. It needs
  private units, GPU reruns and the job matrix and gates of the archive.
