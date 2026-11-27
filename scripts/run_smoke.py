"""Replay the development smoke fixture through the engine's own HTTP server."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

FIXTURE = Path("/root/fixtures/development-smoke.json")
GRADER = "/root/muse_grader"
PORT = 8111


def run(checkpoint: str, engine_args: list[str], debug: bool = False) -> dict:
    sys.path.insert(0, GRADER)
    return asyncio.run(_run(checkpoint, engine_args, debug))


async def _run(checkpoint: str, engine_args: list[str], debug: bool) -> dict:
    from aiohttp import web
    from transformers import AutoTokenizer

    from grader import Workload, replay
    from museengine.model import MuseModel
    from museengine.scheduler import Engine
    from museengine.server import Server
    from museengine.warmup import warm_up

    started = time.time()
    timeline = []

    def log(message):
        stamp = time.time() - started
        timeline.append(f"{stamp:7.2f}s {message}")
        print(f"[{stamp:7.2f}s] {message}", flush=True)

    options = _parse(engine_args)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                              trust_remote_code=False)
    model = MuseModel(checkpoint, "cuda:0", page_size=options["page_size"],
                      max_batch_tokens=options["max_batch_tokens"],
                      max_seqs=options["max_seqs"], kv_gib=options["kv_gib"],
                      log=log)
    engine = Engine(model, max_batch_tokens=options["max_batch_tokens"],
                    prefill_tokens=options["prefill_tokens"],
                    max_seqs=options["max_seqs"], log=log)
    task = asyncio.create_task(engine.run())
    warm_up(model, engine, log=log)

    server = Server(engine, tokenizer, model_name="muse-grading", log=log)
    app = web.Application(client_max_size=64 * 2 ** 20)
    app.router.add_post("/v1/completions", server.completions)
    app.router.add_get("/health", server.health)
    app.router.add_get("/metrics", server.metrics)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", PORT)
    await site.start()
    log("server listening")

    fixture = json.loads(FIXTURE.read_text())
    workload = Workload.load(FIXTURE)
    rows = await replay(workload, f"http://127.0.0.1:{PORT}/v1/completions")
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
        "metrics": dict(engine.stats),
    }
    if debug and not verdict["token_ids_match"]:
        verdict["first_divergence"] = _diverge(row.get("token_ids") or [],
                                               expected["token_ids"])
    await runner.cleanup()
    engine.close()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    return verdict


def _diverge(got, want):
    for index, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return {"index": index, "got": a, "want": b,
                    "got_tail": got[index:index + 5], "want_tail": want[index:index + 5]}
    return {"index": min(len(got), len(want)), "note": "one is a prefix of the other"}


def _parse(engine_args: list[str]) -> dict:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--max-batch-tokens", type=int, default=1024)
    parser.add_argument("--prefill-tokens", type=int, default=1024)
    parser.add_argument("--max-seqs", type=int, default=96)
    parser.add_argument("--kv-gib", type=float, default=None)
    args = parser.parse_args(engine_args)
    return {"page_size": args.page_size, "max_batch_tokens": args.max_batch_tokens,
            "prefill_tokens": args.prefill_tokens, "max_seqs": args.max_seqs,
            "kv_gib": args.kv_gib}
