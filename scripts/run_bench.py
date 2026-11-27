"""Replay a synthetic arrival schedule against the engine and score latencies.

Uses the pinned grader's own client and latency definition so the numbers mean
the same thing the host's numbers will.  The scored workload is held out from
the arm, so the request mix, the gamma arrival model and the per-category
latency targets come from the protocol and the prompts are development ones.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

GRADER = "/root/muse_grader"
CHECKPOINT_REVISION = "cec94fcfd6512f2cfe708138c32533b346ea4f69"

# Protocol: HLS targets per category.
TARGETS = {
    "function": (300.0, 50.0),
    "math": (300.0, 50.0),
    "chat": (500.0, 50.0),
    "long": (1000.0, 50.0),
}
# Protocol: coefficient of variation for session-start gaps.
CV = {"function": 1.5, "math": 1.0, "chat": 1.0, "long": 1.0}
MIX = {"function": 0.60, "chat": 0.18, "math": 0.12, "long": 0.10}


def run(checkpoint: str, engine_args: list[str], *, workload: str = "mixed",
        rate: float = 1.15, seconds: float = 60.0, seed: int = 42,
        pool_seed: int | None = None) -> dict:
    """``seed`` draws the arrival schedule; ``pool_seed`` draws the prompts.

    They default to the same value.  Passing them separately replays the same
    requests under an independently seeded arrival schedule, which is how the
    protocol builds its extra high-rate groups.
    """
    sys.path.insert(0, GRADER)
    sys.path.insert(0, "/root")
    return asyncio.run(_run(checkpoint, engine_args, workload, rate, seconds, seed,
                            seed if pool_seed is None else pool_seed))


def _schedule(requests, rate, seconds, seed):
    """Gamma session-start gaps at the offered rate, per protocol CVs."""
    rng = random.Random(seed)
    clock = 0.0
    scheduled = []
    index = 0
    while clock < seconds * 1000.0:
        item = dict(requests[index % len(requests)])
        item["id"] = f"{item['id']}-{index}"
        item["arrival_ms"] = round(clock, 3)
        scheduled.append(item)
        cv = CV[item["category"]]
        shape = 1.0 / (cv * cv)
        gap = rng.gammavariate(shape, 1000.0 / (rate * shape))
        clock += gap
        index += 1
    return scheduled


def _write_workload(path: Path, scheduled):
    rows = []
    for item in scheduled:
        ttft, tpot = TARGETS[item["category"]]
        rows.append({"id": item["id"], "arrival_ms": item["arrival_ms"],
                     "prompt_token_ids": item["prompt_token_ids"],
                     "max_tokens": item["max_tokens"],
                     "ttft_ms": ttft, "tpot_ms": tpot})
    path.write_text(json.dumps({
        "version": 1, "model": "muse-grading",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "stop_token_ids": [200001, 200008], "timeout_s": 600.0,
        "dispatch_slack_ms": 500.0, "requests": rows}))


async def _run(checkpoint, engine_args, workload, rate, seconds, seed, pool_seed):
    from transformers import AutoTokenizer

    from grader import Workload, replay
    from scripts.devprompts import build
    from scripts.serve_local import Harness, options_from, spec_report

    started = time.time()
    timeline = []

    def log(message):
        stamp = time.time() - started
        timeline.append(f"{stamp:7.2f}s {message}")
        print(f"[{stamp:7.2f}s] {message}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                              trust_remote_code=False)
    pool = build(tokenizer, Path("/cache/datasets"), count=160, seed=pool_seed)
    by_category = {}
    for item in pool:
        by_category.setdefault(item["category"], []).append(item)
    log("prompt pool: " + ", ".join(
        f"{name}={len(rows)} (median {statistics.median(len(r['prompt_token_ids']) for r in rows):.0f} tok)"
        for name, rows in sorted(by_category.items())))

    if workload == "decode":
        pool = [i for i in pool if i["category"] in ("chat", "math")]

    scheduled = _schedule(pool, rate, seconds, seed)
    harness = Harness(checkpoint, options_from(engine_args), log=log)
    await harness.start()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "workload.json"
        _write_workload(path, scheduled)
        loaded = Workload.load(path)
        log(f"replaying {len(loaded.requests)} requests at {rate}/s for {seconds}s")
        begin = time.perf_counter()
        rows = await replay(loaded, harness.endpoint)
        wall = time.perf_counter() - begin
    log(f"replay finished in {wall:.1f}s")

    index = {item["id"]: item for item in scheduled}
    measured = []
    errors = []
    for row in rows:
        if "error" in row:
            errors.append({"id": row["id"], "error": row["error"]})
            continue
        count = len(row["token_ids"])
        ttft = row["first_ms"] - row["sent_ms"]
        tpot = (row["last_ms"] - row["first_ms"]) / (count - 1) if count > 1 else 0.0
        category = index[row["id"]]["category"]
        target_ttft, target_tpot = TARGETS[category]
        measured.append({
            "id": row["id"], "category": category,
            "arrival_ms": index[row["id"]]["arrival_ms"],
            "prompt": len(index[row["id"]]["prompt_token_ids"]), "tokens": count,
            "ttft_ms": ttft, "tpot_ms": tpot,
            "r": max(ttft / target_ttft, tpot / target_tpot),
            "meets": ttft <= target_ttft and tpot <= target_tpot,
        })

    summary = {
        "rate": rate, "seconds": seconds, "seed": seed, "pool_seed": pool_seed,
        "workload": workload,
        "engine_args": engine_args, "requests": len(rows), "errors": errors,
        "wall_seconds": round(wall, 2),
        "engine": dict(harness.engine.stats),
        "speculation": spec_report(harness),
        "kv": harness.model.cache.describe(),
        "timeline": timeline,
    }
    if measured:
        summary["generated_tokens"] = sum(m["tokens"] for m in measured)
        summary["prompt_tokens"] = sum(m["prompt"] for m in measured)
        summary["output_tokens_per_s"] = round(summary["generated_tokens"] / wall, 1)
        summary["hls_r_geomean"] = round(math.exp(statistics.fmean(
            math.log(m["r"]) for m in measured)), 4)
        summary["meets_targets"] = round(
            sum(1 for m in measured if m["meets"]) / len(measured), 4)
        for name in sorted({m["category"] for m in measured}):
            rows_c = [m for m in measured if m["category"] == name]
            summary[f"{name}_n"] = len(rows_c)
            summary[f"{name}_ttft_p50"] = round(statistics.median(
                m["ttft_ms"] for m in rows_c), 1)
            summary[f"{name}_ttft_p95"] = round(_quantile(
                [m["ttft_ms"] for m in rows_c], 0.95), 1)
            summary[f"{name}_tpot_p50"] = round(statistics.median(
                m["tpot_ms"] for m in rows_c), 2)
            summary[f"{name}_r_geomean"] = round(math.exp(statistics.fmean(
                math.log(m["r"]) for m in rows_c)), 4)
        summary["slowest"] = sorted(measured, key=lambda m: -m["r"])[:5]
        summary["buckets"] = _buckets(measured, seconds)
    await harness.stop()
    return summary


def _buckets(measured, seconds, width: float = 30.0):
    """Latency by arrival time, so a saturated server's drift is visible.

    A replay whose offered rate exceeds the server's service rate builds a
    backlog, and its 60 s numbers then flatter it: the queue has not finished
    growing yet.  Bucketing by arrival time shows whether the server reached a
    steady state or kept falling behind.
    """
    rows = []
    edge = 0.0
    while edge < seconds * 1000.0:
        inside = [m for m in measured if edge <= m["arrival_ms"] < edge + width * 1000.0]
        if inside:
            rows.append({
                "from_s": round(edge / 1000.0, 1),
                "to_s": round(edge / 1000.0 + width, 1),
                "n": len(inside),
                "ttft_p50": round(statistics.median(m["ttft_ms"] for m in inside), 1),
                "ttft_p95": round(_quantile([m["ttft_ms"] for m in inside], 0.95), 1),
                "tpot_p50": round(statistics.median(m["tpot_ms"] for m in inside), 2),
                "r_geomean": round(math.exp(statistics.fmean(
                    math.log(m["r"]) for m in inside)), 4),
                "meets": round(sum(1 for m in inside if m["meets"]) / len(inside), 4),
            })
        edge += width * 1000.0
    return rows


def _quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
