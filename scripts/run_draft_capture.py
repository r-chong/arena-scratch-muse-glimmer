"""Record this engine's drafted blocks, for comparison with the reference.

The drafted tokens are an optimization, never part of the served output, so
nothing in the correctness gate can detect a subtly wrong drafter -- it would
only show up as a lower acceptance rate.  This captures the drafter's actual
proposals so a second job can check them against the pinned reference
assistant model token for token.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

GRADER = "/root/muse_grader"


def run(checkpoint: str, engine_args: list[str], count: int = 8,
        seed: int = 11, max_tokens: int = 48) -> dict:
    sys.path.insert(0, GRADER)
    sys.path.insert(0, "/root")
    return asyncio.run(_run(checkpoint, engine_args, count, seed, max_tokens))


async def _run(checkpoint, engine_args, count, seed, max_tokens):
    import aiohttp

    from transformers import AutoTokenizer

    from scripts.devprompts import build, digest
    from scripts.serve_local import Harness, options_from

    started = time.time()

    def log(message):
        print(f"[{time.time() - started:7.2f}s] {message}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                              trust_remote_code=False)
    pool = build(tokenizer, Path("/cache/datasets"), count=40, seed=seed)
    log(f"{len(pool)} development prompts, digest {digest(pool)[:16]}")
    # Spread across categories and prompt lengths, including one that is longer
    # than the drafter's 2048-token context window so the skipping path runs.
    pool = sorted(pool, key=lambda item: len(item["prompt_token_ids"]))
    picks = [pool[int(i * (len(pool) - 1) / max(count - 1, 1))] for i in range(count)]

    harness = Harness(checkpoint, options_from(engine_args), log=log)
    await harness.start()
    harness.engine.spec_trace = []
    records = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        for item in picks:
            harness.engine.spec_trace.clear()
            payload = {"model": "muse-grading", "prompt": item["prompt_token_ids"],
                       "max_tokens": max_tokens, "stream": True}
            async with session.post(harness.endpoint, json=payload) as response:
                if response.status != 200:
                    raise RuntimeError(f"{item['id']}: HTTP {response.status} "
                                       f"{await response.text()}")
                async for _line in response.content:
                    pass
            blocks = list(harness.engine.spec_trace)
            log(f"{item['id']}: prompt={len(item['prompt_token_ids'])} "
                f"blocks={len(blocks)}")
            records.append({"id": item["id"], "category": item.get("category"),
                            "prompt_token_ids": item["prompt_token_ids"],
                            "blocks": blocks[:4]})
    report = {"records": records, "count": len(records),
              "engine_args": engine_args,
              "speculation": dict(harness.engine.stats_spec),
              "total_blocks": sum(len(r["blocks"]) for r in records)}
    await harness.stop()
    return report
