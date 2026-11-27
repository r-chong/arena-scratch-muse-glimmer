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

base = (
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
)
# The grader's HFReference passes `device_map`, which transformers routes
# through accelerate.  Only the reference job ever imports it; it is never in
# the serving path, so it lives in its own image layer.
reference_base = base.pip_install("accelerate==1.13.0")


def with_sources(built):
    """Local sources go last so edits do not rebuild the pip layers."""
    return (built
            .add_local_dir("/arm/museengine", "/root/museengine")
            .add_local_dir("/shared/bench/muse_grader", "/root/muse_grader")
            .add_local_dir("/shared/fixtures", "/root/fixtures")
            .add_local_dir("/arm/scripts", "/root/scripts")
            .add_local_dir("/arm/infra", "/root/infra"))


image = with_sources(base)
reference_image = with_sources(reference_base)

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
          rate: float = 1.15, seconds: float = 60.0, seed: int = 42,
          pool_seed: int | None = None):
    """Drive a synthetic arrival schedule and report HLS-style latencies."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_bench import run

    result = run(CHECKPOINT, engine_args or [], workload=workload, rate=rate,
                 seconds=seconds, seed=seed, pool_seed=pool_seed)
    cache.commit()
    return result


@app.function(volumes=VOLUMES, timeout=1800, memory=16384, cpu=4.0)
def inspect_drafter(source: str = ""):
    """CPU-only: dump the drafter checkpoint layout and reference sources."""
    import sys

    sys.path.insert(0, "/root")
    from infra.inspect_drafter import inspect, dump_source

    from infra.inspect_drafter import dump_files, grep_tree

    from infra.inspect_drafter import extract

    if source.startswith("extract:"):
        return extract(source[8:])
    if source.startswith("grep:"):
        return grep_tree(source[5:])
    if source.startswith("files:"):
        return dump_files(source[6:].split(","))
    if source:
        return {"source": source, "text": dump_source(source)}
    return inspect(DRAFTER, CHECKPOINT)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=5400, memory=131072, cpu=12.0)
def launch_check(extra: list[str] | None = None):
    """Run the committed launch commands as subprocesses and grade them."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_launch import run

    result = run(CHECKPOINT, DRAFTER, extra or [])
    cache.commit()
    return result


@app.function(gpu=GPU, volumes=VOLUMES, timeout=5400, memory=131072, cpu=12.0)
def stress(engine_args: list[str] | None = None, kv_gib: float | None = None):
    """Exercise maximum-length prompts, long generations and KV exhaustion."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_stress import run

    result = run(CHECKPOINT, engine_args or [], kv_gib=kv_gib)
    cache.commit()
    return result


@app.function(gpu=GPU, volumes=VOLUMES, timeout=3600, memory=131072, cpu=12.0)
def profile(engine_args: list[str] | None = None):
    """Micro-benchmark decode and prefill step costs."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_profile import run

    result = run(CHECKPOINT, engine_args or [])
    cache.commit()
    return result


@app.function(gpu=GPU, volumes=VOLUMES, timeout=7200, memory=131072, cpu=12.0,
              image=reference_image)
def reference_check(records: list[dict]):
    """Teacher-force served continuations against the pinned HF BF16 reference."""
    import sys

    sys.path.insert(0, "/root/muse_grader")
    sys.path.insert(0, "/root")
    from scripts.run_reference import run

    return run(CHECKPOINT, CHECKPOINT_REVISION, records)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=5400, memory=131072, cpu=12.0)
def draft_capture(engine_args: list[str] | None = None, count: int = 8, seed: int = 11):
    """Record the drafter's actual proposals through the real serving path."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_draft_capture import run

    result = run(CHECKPOINT, engine_args or [], count=count, seed=seed)
    cache.commit()
    return result


@app.function(gpu=GPU, volumes=VOLUMES, timeout=7200, memory=131072, cpu=12.0,
              image=reference_image)
def draft_reference(records: list[dict]):
    """Compare recorded proposals with the reference assistant model."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_draft_reference import run

    result = run(CHECKPOINT, DRAFTER, records)
    cache.commit()
    return result


@app.function(gpu=GPU, volumes=VOLUMES, timeout=7200, memory=131072, cpu=16.0)
def capture(engine_args: list[str] | None = None, count: int = 48, seed: int = 7):
    """Serve a set of development prompts and return the exact continuations."""
    import sys

    sys.path.insert(0, "/root")
    from scripts.run_capture import run

    result = run(CHECKPOINT, engine_args or [], count=count, seed=seed)
    cache.commit()
    return result


@app.local_entrypoint()
def main(action: str = "environment_report", args: str = "", rate: float = 1.15,
         seconds: float = 60.0, seed: int = 42, count: int = 48,
         out: str = "", workload: str = "mixed", records: str = "",
         kv_gib: float = 0.0, pool_seed: int = 0):
    import json
    import pathlib

    engine_args = args.split() if args else []
    # `--spec` is shorthand for the pinned drafter at its pinned draft length,
    # so every action can be run in either configuration.
    if "--spec" in engine_args:
        at = engine_args.index("--spec")
        engine_args[at:at + 1] = ["--drafter", DRAFTER, "--num-speculative-tokens", "15"]
    if action == "environment_report":
        result = environment_report.remote()
    elif action == "smoke":
        result = smoke.remote(engine_args)
    elif action == "bench":
        result = bench.remote(engine_args, workload, rate, seconds, seed,
                              pool_seed or None)
    elif action == "inspect":
        result = inspect_drafter.remote(args)
    elif action == "launch":
        result = launch_check.remote(engine_args)
    elif action == "stress":
        result = stress.remote(engine_args, kv_gib if kv_gib > 0 else None)
    elif action == "profile":
        result = profile.remote(engine_args)
    elif action == "capture":
        result = capture.remote(engine_args, count, seed)
    elif action == "reference":
        payload = json.loads(pathlib.Path(records).read_text())
        result = reference_check.remote(payload["records"])
    elif action == "draftcheck":
        if not any(a.startswith("--drafter") for a in engine_args):
            engine_args += ["--drafter", DRAFTER]
        captured = draft_capture.remote(engine_args, count, seed)
        graded = draft_reference.remote(captured["records"])
        result = {"capture": {k: v for k, v in captured.items() if k != "records"},
                  "reference": graded}
    elif action == "verify":
        captured = capture.remote(engine_args, count, seed)
        if out:
            pathlib.Path(out.replace(".json", "-capture.json")).write_text(
                json.dumps(captured))
        graded = reference_check.remote(captured["records"])
        result = {"capture": {k: v for k, v in captured.items() if k != "records"},
                  "reference": graded}
    else:
        raise SystemExit(f"unknown action {action}")
    text = json.dumps(result, indent=2, default=str)
    if out:
        pathlib.Path(out).write_text(text + "\n")
        print(f"wrote {out} ({len(text)} bytes)")
        brief = {k: v for k, v in result.items()
                 if not isinstance(v, (list, dict)) or k in ("kv", "engine", "reference")}
        print(json.dumps(brief, indent=2, default=str)[:4000])
    else:
        print(text)
