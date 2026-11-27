"""Serve development prompts and capture the exact continuations.

The captured records feed ``run_reference``, which teacher-forces them against
the pinned HF BF16 model -- the same gate the grader applies.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path


def run(checkpoint: str, engine_args: list[str], *, count: int = 48, seed: int = 7) -> dict:
    sys.path.insert(0, "/root")
    sys.path.insert(0, "/root/muse_grader")
    return asyncio.run(_run(checkpoint, engine_args, count, seed))


async def _run(checkpoint, engine_args, count, seed):
    import aiohttp
    from transformers import AutoTokenizer

    from scripts.devprompts import build, digest
    from scripts.serve_local import Harness, options_from, spec_report

    started = time.time()
    timeline = []

    def log(message):
        timeline.append(f"{time.time() - started:7.2f}s {message}")
        print(f"[{time.time() - started:7.2f}s] {message}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                              trust_remote_code=False)
    requests = build(tokenizer, Path("/cache/datasets"), count=count, seed=seed)
    log(f"{len(requests)} development prompts, digest {digest(requests)[:16]}")
    harness = Harness(checkpoint, options_from(engine_args), log=log)
    await harness.start()

    records = []
    async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=900),
            connector=aiohttp.TCPConnector(limit=0)) as session:
        async def one(item):
            payload = {"model": "muse-grading", "prompt": item["prompt_token_ids"],
                       "n": 1, "temperature": 0, "stream": True,
                       "max_tokens": item["max_tokens"], "add_special_tokens": False,
                       "skip_special_tokens": True,
                       "stop_token_ids": [200001, 200008], "return_token_ids": True,
                       "stream_options": {"include_usage": True}}
            tokens, text, finish = [], [], None
            async with session.post(harness.endpoint, json=payload) as response:
                if response.status != 200:
                    return {"id": item["id"], "error": f"HTTP {response.status}"}
                async for raw in response.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    body = line[5:].strip()
                    if body == b"[DONE]":
                        break
                    event = json.loads(body)
                    for choice in event.get("choices", []):
                        tokens.extend(choice.get("token_ids") or [])
                        text.append(choice.get("text", ""))
                        finish = choice.get("finish_reason") or finish
            return {"id": item["id"], "category": item["category"],
                    "prompt_token_ids": item["prompt_token_ids"],
                    "token_ids": tokens, "text": "".join(text), "finish_reason": finish}

        records = await asyncio.gather(*(one(item) for item in requests))
    log("capture complete")
    await harness.stop()
    lengths = sorted(len(r.get("token_ids") or []) for r in records)
    return {"records": records, "timeline": timeline,
            "digest": digest(requests),
            "n_records": len(records),
            "output_lengths": {"min": lengths[0], "median": lengths[len(lengths) // 2],
                               "max": lengths[-1],
                               "ge50": sum(1 for v in lengths if v >= 50)},
            "engine": dict(harness.engine.stats),
            "speculation": spec_report(harness)}
