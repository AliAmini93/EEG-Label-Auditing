"""Numerical profiles for network training, the device choice and the receipt of the numerical state of a process.

Profiles (`--numerics` on every command that trains a network):

historical
    The library defaults under which the archived network refits were produced. No deterministic algorithms; cuDNN
    may choose its convolution kernels and may use TF32 for them (PyTorch default `cudnn.allow_tf32 = True`); TF32 is
    off for matrix products (PyTorch default); `cudnn.benchmark = False`. Every historical recipe names this profile.
    Archived jobs were not run under a deterministic profile: repeats of ShallowConvNet in this mode on one GPU
    changed 0.04-0.29 % of held-out predictions; EEGNet repeated bit for bit on the tested routes.
deterministic_fp32
    Proposed default for NEW network training (owner decision O4 pending; not a description of any archived job).
    `torch.use_deterministic_algorithms(True)` without the warn-only downgrade, `cudnn.deterministic = True`,
    `cudnn.benchmark = False`, TF32 off for convolutions and matrix products, float32 matrix-product precision
    "highest", one intra-op CPU thread, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before CUDA is initialised.
    An operation without a deterministic implementation raises an error instead of falling back.

What the deterministic profile does and does not give (evidence: one RTX 5090, torch 2.9.1, cuDNN 9.10, two networks,
synthetic data and 83 Dreyer2023 participants): repeats at a fixed group layout and sibling label or input changes
were bit-identical on synthetic data, and groups of 55 and mixed groups of 30 gave bit-identical models on the tested
real-data routes. Groups of 110 and single models followed slightly different numerical paths on synthetic data, and
deterministic kernels WITH TF32 departed clearly from both other modes. Nothing here proves invariance to the group
size, the device, the driver or the library versions. Groups are never resized. An explicitly requested device or
profile is never replaced: an unsupported request stops the run. `--device auto` (the default) takes CUDA if it is
available and otherwise the CPU, and records that choice and its reason in every receipt.

Nothing in this module changes a statistic; it only sets and records process state. torch is imported lazily.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

PROFILES = ("historical", "deterministic_fp32")
DEFAULT_NEW_TRAINING = "deterministic_fp32"          # proposed default (owner decision O4 open); historical recipes name "historical"
CUBLAS_WORKSPACE = ":4096:8"
_CUBLAS_DETERMINISTIC = (":4096:8", ":16:8")
ENV_KEYS = ("CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "CUDA_VISIBLE_DEVICES",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

# Declared flag values per profile (None: not set by the profile; recorded only)
DECLARED = {
    "historical": {"deterministic_algorithms": False, "deterministic_warn_only": False, "cudnn_deterministic": False,
                   "cudnn_benchmark": False, "cudnn_allow_tf32": True, "matmul_allow_tf32": False,
                   "float32_matmul_precision": "highest", "num_threads": None},
    "deterministic_fp32": {"deterministic_algorithms": True, "deterministic_warn_only": False, "cudnn_deterministic": True,
                           "cudnn_benchmark": False, "cudnn_allow_tf32": False, "matmul_allow_tf32": False,
                           "float32_matmul_precision": "highest", "num_threads": 1},
}


class NumericsError(RuntimeError):
    """The requested profile or device cannot be honoured; the run stops (no fallback)."""


def _cuda_initialised() -> bool:
    torch = sys.modules.get("torch")
    return bool(torch is not None and torch.cuda.is_initialized())


def prepare(profile: str) -> None:
    """Process environment of a profile. Call before CUDA is initialised (ideally before torch is imported).

    deterministic_fp32 needs CUBLAS_WORKSPACE_CONFIG when cuBLAS creates its handle; if CUDA is already initialised
    without it, the request cannot be honoured and the run stops."""
    if profile not in PROFILES:
        raise NumericsError(f"unknown numerical profile {profile!r}; choose one of {', '.join(PROFILES)}")
    if profile != "deterministic_fp32":
        return
    cur = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if cur is not None and cur not in _CUBLAS_DETERMINISTIC:
        raise NumericsError(f"CUBLAS_WORKSPACE_CONFIG={cur!r} is not a deterministic setting (use {CUBLAS_WORKSPACE})")
    if cur is None:
        if _cuda_initialised():
            raise NumericsError("CUDA was initialised before the deterministic profile could set CUBLAS_WORKSPACE_CONFIG; "
                                "start a fresh process")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE


def select_device(torch, requested: str) -> tuple:
    """(torch.device, reason). 'cpu'; 'cuda' or 'cuda:N' stop if CUDA is unavailable; 'auto' takes CUDA if available,
    else the CPU, and says which (the reason goes into every receipt)."""
    req = (requested or "auto").strip()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), "auto: CUDA available"
        return torch.device("cpu"), "auto: CUDA not available, CPU used"
    if req == "cpu":
        return torch.device("cpu"), "requested"
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise NumericsError(f"--device {req} requested but CUDA is not available (no fallback to the CPU)")
        dev = torch.device(req)
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise NumericsError(f"--device {req}: only {torch.cuda.device_count()} CUDA device(s) visible")
        return dev, "requested"
    raise NumericsError(f"unsupported device {req!r} (cpu, cuda, cuda:N or auto)")


def apply(profile: str, torch, device) -> dict:
    """Set the declared flags of the profile, check the resulting state and return it (stop on any mismatch)."""
    prepare(profile)
    dec = DECLARED[profile]
    if dec["num_threads"] is not None:
        torch.set_num_threads(dec["num_threads"])
    torch.use_deterministic_algorithms(dec["deterministic_algorithms"], warn_only=False)
    torch.backends.cudnn.deterministic = dec["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = dec["cudnn_benchmark"]
    torch.backends.cudnn.allow_tf32 = dec["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = dec["matmul_allow_tf32"]
    torch.set_float32_matmul_precision(dec["float32_matmul_precision"])
    st = state(torch, device)
    bad = check(profile, st)
    if bad:
        raise NumericsError("numerical state differs from profile " + profile + ": " + "; ".join(bad))
    return st


def check(profile: str, st: dict) -> list[str]:
    """Differences between the declared profile and a recorded state (empty list: consistent)."""
    bad = []
    for k, v in DECLARED[profile].items():
        if v is not None and st.get(k) != v:
            bad.append(f"{k}: declared {v!r}, found {st.get(k)!r}")
    if profile == "deterministic_fp32" and st.get("env", {}).get("CUBLAS_WORKSPACE_CONFIG") not in _CUBLAS_DETERMINISTIC:
        bad.append("CUBLAS_WORKSPACE_CONFIG not set to a deterministic value")
    return bad


def driver_version() -> str | None:
    """NVIDIA driver version from nvidia-smi (None if not available). No device serial or UUID is recorded."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=20, check=True).stdout.strip().splitlines()
        return out[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def state(torch, device) -> dict:
    """Numerical state of this process (library versions, device, threads, precision, determinism, environment)."""
    dev = torch.device(device)
    st = {"python": platform.python_version(), "torch": torch.__version__, "cuda_build": torch.version.cuda,
          "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
          "device": str(dev), "num_threads": torch.get_num_threads(), "num_interop_threads": torch.get_num_interop_threads(),
          "default_dtype": str(torch.get_default_dtype()),
          "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
          "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
          "cudnn_deterministic": bool(torch.backends.cudnn.deterministic), "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
          "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32), "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
          "float32_matmul_precision": torch.get_float32_matmul_precision(),
          "env": {k: os.environ.get(k) for k in ENV_KEYS}}
    if dev.type == "cuda":
        i = dev.index if dev.index is not None else torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(i)
        st.update({"device_name": torch.cuda.get_device_name(i), "compute_capability": f"{cap[0]}.{cap[1]}",
                   "driver": driver_version()})
    return st


def group_layout(jobs: list, max_group: int) -> dict:
    """The groups in which the (fold, run) models are trained: sizes, slots and a hash (no data, no participant)."""
    if max_group < 1:
        raise ValueError("max_group must be at least 1")
    chunks = [[list(map(int, j)) for j in jobs[i:i + max_group]] for i in range(0, len(jobs), max_group)]
    return {"max_group": int(max_group), "models": len(jobs), "group_sizes": [len(c) for c in chunks],
            "slots": chunks, "sha256": hashlib.sha256(json.dumps(chunks).encode()).hexdigest()}


def receipt(profile: str, st: dict, device_reason: str, layouts: dict | None = None) -> dict:
    """Receipt block for RUN_RECEIPT files: profile, device choice, recorded state, group layouts."""
    return {"numerics_profile": profile, "device_choice": device_reason, "numerical_state": st,
            "state_matches_profile": not check(profile, st), "group_layouts": layouts or {},
            "note": ("deterministic_fp32 is the proposed default for new training (owner decision pending); "
                     "historical reproduces the archived library defaults; neither is a claim about archived jobs")}


def add_arguments(p, default: str = DEFAULT_NEW_TRAINING) -> None:
    """--numerics and --device for a command that trains networks."""
    p.add_argument("--numerics", choices=PROFILES, default=default,
                   help=f"numerical profile (default {default}: deterministic FP32, proposed for new training; "
                        "the archived refits used 'historical' and every historical recipe names it)")
    p.add_argument("--device", default="auto",
                   help="cpu, cuda, cuda:N or auto (auto: CUDA if available, else the CPU, choice recorded; an explicit cuda stops if unavailable)")


def setup(a) -> tuple:
    """For a command: environment, torch import, device, flags; returns (torch, device, receipt_without_layouts)."""
    prepare(a.numerics)
    import torch

    dev, why = select_device(torch, a.device)
    st = apply(a.numerics, torch, dev)
    print(f"numerics: profile {a.numerics}, device {dev} ({why})", file=sys.stderr, flush=True)
    return torch, dev, receipt(a.numerics, st, why)
