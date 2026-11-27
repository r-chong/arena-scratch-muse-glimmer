"""Replay the development smoke fixture through the engine's own HTTP server."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

FIXTURE = Path("/root/fixtures/development-smoke.json")
GRADER = "/root/muse_grader"


def run(checkpoint: str, engine_args: list[str], debug: bool = False) -> dict:
    sys.path.insert(0, GRADER)
    sys.path.insert(0, "/root")
    return asyncio.run(_run(checkpoint, engine_args, debug))


async def _run(checkpoint: str, engine_args: list[str], debug: bool) -> dict:
    from grader import Workload, replay

    from scripts.serve_local import Harness, options_from, spec_report

    started = time.time()
    timeline = []

    def log(message):
        timeline.append(f"{time.time() - started:7.2f}s {message}")
        print(f"[{time.time() - started:7.2f}s] {message}", flush=True)

    harness = Harness(checkpoint, options_from(engine_args), log=log)
    await harness.start()

    fixture = json.loads(FIXTURE.read_text())
    workload = Workload.load(FIXTURE)
    rows = await replay(workload, harness.endpoint)
    log("replay complete")

    expected = fixture["requests"][0]["expected_completion"]
    row = rows[0]
    verdict = {
        "timeline": timeline,
        "row": {k: v for k, v in row.items() if k != "token_ids"},
        "served_token_ids": row.get("token_ids"),
        "expected_token_ids": expected["token_ids"],
        "served_text": row.get("text"),
        "expected_text": expected["text"],
        "token_ids_match": row.get("token_ids") == expected["token_ids"],
        "text_match": row.get("text") == expected["text"],
        "finish_match": row.get("finish_reason") == expected["finish_reason"],
        "usage_match": row.get("usage") == expected["usage"],
        "error": row.get("error"),
        "graph_buckets": list(harness.model.graph_buckets),
        "metrics": dict(harness.engine.stats),
        "speculation": spec_report(harness),
    }
    if debug and not verdict["token_ids_match"]:
        verdict["first_divergence"] = _diverge(row.get("token_ids") or [],
                                               expected["token_ids"])
    await harness.stop()
    return verdict


def _diverge(got, want):
    for index, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return {"index": index, "got": a, "want": b,
                    "got_tail": got[index:index + 5], "want_tail": want[index:index + 5]}
    return {"index": min(len(got), len(want)), "note": "one is a prefix of the other"}
