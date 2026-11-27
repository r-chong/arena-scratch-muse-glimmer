"""Modal harness for developing and measuring the scratch Muse engine.

Everything scored runs on one H100 80 GB with the versions pinned in
``/shared/bench/common-stack.lock``.
"""

from __future__ import annotations

import modal

CHECKPOINT_REVISION = "cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER_REVISION = "c676cce91658f9568aaf264a416211e2782735b7"
WEIGHTS_ROOT = "/weights"
CACHE_ROOT = "/cache"
CHECKPOINT = f"{WEIGHTS_ROOT}/{CHECKPOINT_REVISION}"
DRAFTER = f"{WEIGHTS_ROOT}/{DRAFTER_REVISION}"
GPU = "H100:1"

PINS = [
    "torch==2.15.0",
    "safetensors==0.8.0",
    "numpy==2.3.4",
    "tokenizers==0.23.1",
    "transformers==5.19.0",
    "flashinfer-python==0.7.1",
    "aiohttp==3.14.5",
    "einops==0.8.2",
    "ninja==1.13.2",
    "nvidia-ml-py==13.615.71",
    "cuda-toolkit==13.2.2",
]

weights = modal.Volume.from_name("muse-weights", create_if_missing=True)
cache = modal.Volume.from_name("muse-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(*PINS)
    .env({
        "FLASHINFER_CACHE_DIR": f"{CACHE_ROOT}/flashinfer",
        "TRITON_CACHE_DIR": f"{CACHE_ROOT}/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{CACHE_ROOT}/inductor",
        "HF_HOME": f"{CACHE_ROOT}/hf",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_dir("/arm/museengine", "/root/museengine")
    .add_local_dir("/shared/bench/muse_grader", "/root/muse_grader")
    .add_local_dir("/shared/fixtures", "/root/fixtures")
    .add_local_dir("/arm/scripts", "/root/scripts")
)

app = modal.App("muse-engine", image=image)
VOLUMES = {WEIGHTS_ROOT: weights, CACHE_ROOT: cache}


@app.function(gpu=GPU, volumes=VOLUMES, timeout=3600, memory=65536, cpu=12.0)
def environment_report():
    """Confirm the pinned stack imports and the GPU is the expected H100."""
    import importlib.metadata as md
    import subprocess

    import torch

    report = {
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "gpu": str(torch.cuda.get_device_name(0)),
        "capability": ".".join(str(v) for v in torch.cuda.get_device_capability(0)),
        "total_gib": round(torch.cuda.mem_get_info(0)[1] / 2 ** 30, 2),
    }
    for name in ("flashinfer-python", "transformers", "tokenizers", "safetensors",
                 "numpy", "triton", "aiohttp"):
        try:
            report[name] = md.version(name)
        except md.PackageNotFoundError:
            report[name] = None
    try:
        report["nvcc"] = subprocess.run(["nvcc", "--version"], capture_output=True,
                                        text=True).stdout.strip().splitlines()[-1]
    except Exception as exc:
        report["nvcc"] = f"missing: {exc}"
    import flashinfer

    report["flashinfer_file"] = str(flashinfer.__file__)
    return {k: (v if isinstance(v, (str, int, float, type(None))) else str(v))
            for k, v in report.items()}


@app.function(gpu=GPU, volumes=VOLUMES, timeout=5400, memory=131072, cpu=12.0)
def smoke(engine_args: list[str] | None = None, debug: bool = False):
    """Replay the development smoke fixture through the real SSE path."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_smoke import run

    result = run(CHECKPOINT, engine_args or [], debug=debug)
    cache.commit()
    return result


@app.function(gpu=GPU, volumes=VOLUMES, timeout=7200, memory=131072, cpu=16.0)
def bench(engine_args: list[str] | None = None, workload: str = "mixed",
          rate: float = 1.15, seconds: float = 60.0, seed: int = 42):
    """Drive a synthetic arrival schedule and report HLS-style latencies."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_bench import run

    result = run(CHECKPOINT, engine_args or [], workload=workload, rate=rate,
                 seconds=seconds, seed=seed)
    cache.commit()
    return result


@app.function(gpu=GPU, volumes=VOLUMES, timeout=7200, memory=131072, cpu=12.0)
def reference_check(records: list[dict]):
    """Teacher-force served continuations against the pinned HF BF16 reference."""
    import sys

    sys.path.insert(0, "/root/muse_grader")
    sys.path.insert(0, "/root")
    from scripts.run_reference import run

    return run(CHECKPOINT, CHECKPOINT_REVISION, records)


@app.local_entrypoint()
def main(action: str = "environment_report"):
    import json

    if action == "environment_report":
        print(json.dumps(environment_report.remote(), indent=2, default=str))
    elif action == "smoke":
        print(json.dumps(smoke.remote(), indent=2, default=str))
    else:
        raise SystemExit(f"unknown action {action}")
