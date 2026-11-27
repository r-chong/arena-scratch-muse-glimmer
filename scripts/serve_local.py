"""Start the engine in-process and return a client coroutine factory.

Shared by the smoke, correctness-capture and benchmark scripts so they all
exercise the same server the grader will drive.
"""

from __future__ import annotations

import asyncio
import time

PORT = 8111


class Harness:
    def __init__(self, checkpoint: str, options: dict, log=print):
        self.checkpoint = checkpoint
        self.options = options
        self.log = log
        self.model = None
        self.engine = None
        self.server = None
        self._runner = None
        self._task = None

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{PORT}/v1/completions"

    async def start(self):
        from aiohttp import web
        from transformers import AutoTokenizer

        from museengine.model import MuseModel
        from museengine.scheduler import Engine
        from museengine.server import Server
        from museengine.warmup import warm_up

        options = self.options
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, local_files_only=True,
                                                  trust_remote_code=False)
        self.tokenizer = tokenizer
        drafter_path = options.get("drafter")
        slots = options.get("spec_slots", 16)
        spec_batch = min(options.get("spec_max_batch") or slots, slots)
        reserve_gib, logit_rows = 1.0, options["max_seqs"]
        if drafter_path:
            from museengine.config import DrafterConfig
            from museengine.drafter import estimate_bytes

            logit_rows = min(options["max_seqs"] + spec_batch * 16,
                             options["max_batch_tokens"])
            reserve_gib = 1.0 + estimate_bytes(
                DrafterConfig.from_checkpoint(drafter_path), slots, spec_batch,
                tokenizer.vocab_size + 2048) / 2 ** 30
        self.model = MuseModel(
            self.checkpoint, "cuda:0", page_size=options["page_size"],
            max_batch_tokens=options["max_batch_tokens"], max_seqs=options["max_seqs"],
            kv_gib=options.get("kv_gib"), max_logit_rows=logit_rows,
            reserve_gib=reserve_gib, log=self.log)
        drafter = None
        if drafter_path:
            from museengine.drafter import Drafter

            drafter = Drafter(drafter_path, self.model, slots=slots,
                              max_batch=spec_batch, log=self.log)
        self.drafter = drafter
        self.engine = Engine(self.model, max_batch_tokens=options["max_batch_tokens"],
                             prefill_tokens=options["prefill_tokens"],
                             max_seqs=options["max_seqs"],
                             min_prefill_chunk=options.get("min_prefill_chunk", 128),
                             cuda_graphs=options.get("cuda_graphs", True),
                             drafter=drafter, spec_max_batch=spec_batch,
                             spec_reserve_prefill=options.get("spec_reserve_prefill", True),
                             spec_tokens=options.get("spec_tokens", 15) if drafter else 0,
                             log=self.log)
        self._task = asyncio.create_task(self.engine.run())
        if options.get("warmup", True):
            warm_up(self.model, self.engine, log=self.log)
        self.engine.capture_graphs()
        self.server = Server(self.engine, tokenizer, model_name="muse-grading", log=self.log)
        app = web.Application(client_max_size=64 * 2 ** 20)
        app.router.add_post("/v1/completions", self.server.completions)
        app.router.add_get("/health", self.server.health)
        app.router.add_get("/metrics", self.server.metrics)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        await web.TCPSite(self._runner, "127.0.0.1", PORT).start()
        self.log("server listening")

    async def stop(self):
        if self._runner is not None:
            await self._runner.cleanup()
        if self.engine is not None:
            self.engine.close()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


def options_from(engine_args: list[str]) -> dict:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--max-batch-tokens", type=int, default=640)
    parser.add_argument("--prefill-tokens", type=int, default=512)
    parser.add_argument("--min-prefill-chunk", type=int, default=128)
    parser.add_argument("--max-seqs", type=int, default=96)
    parser.add_argument("--kv-gib", type=float, default=None)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--drafter", default=None)
    parser.add_argument("--spec-slots", type=int, default=16)
    parser.add_argument("--spec-max-batch", type=int, default=None)
    parser.add_argument("--num-speculative-tokens", type=int, default=15)
    parser.add_argument("--no-spec-reserve-prefill", action="store_true")
    args = parser.parse_args(engine_args)
    return {"page_size": args.page_size, "max_batch_tokens": args.max_batch_tokens,
            "prefill_tokens": args.prefill_tokens, "max_seqs": args.max_seqs,
            "kv_gib": args.kv_gib, "warmup": not args.no_warmup,
            "min_prefill_chunk": args.min_prefill_chunk,
            "cuda_graphs": not args.no_cuda_graphs,
            "drafter": args.drafter, "spec_slots": args.spec_slots,
            "spec_max_batch": args.spec_max_batch,
            "spec_tokens": args.num_speculative_tokens,
            "spec_reserve_prefill": not args.no_spec_reserve_prefill}


def timer():
    start = time.perf_counter()
    return lambda: (time.perf_counter() - start) * 1000.0


def spec_report(harness) -> dict:
    """Speculation counters, or ``{}`` when speculation is off."""
    engine = harness.engine
    if not engine.spec_tokens:
        return {}
    spec = dict(engine.stats_spec)
    spec["draft_tokens_per_block"] = engine.spec_tokens
    if spec["drafted"]:
        spec["acceptance"] = round(spec["accepted"] / spec["drafted"], 4)
    if spec["blocks"]:
        spec["tokens_per_block"] = round(1 + spec["accepted"] / spec["blocks"], 3)
        spec["verified_blocks"] = spec["blocks"]
    spec["free_slots"] = engine.drafter.slots.n_free
    return spec
