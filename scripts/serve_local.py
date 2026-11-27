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
        self.model = MuseModel(
            self.checkpoint, "cuda:0", page_size=options["page_size"],
            max_batch_tokens=options["max_batch_tokens"], max_seqs=options["max_seqs"],
            kv_gib=options.get("kv_gib"), log=self.log)
        self.engine = Engine(self.model, max_batch_tokens=options["max_batch_tokens"],
                             prefill_tokens=options["prefill_tokens"],
                             max_seqs=options["max_seqs"],
                             min_prefill_chunk=options.get("min_prefill_chunk", 128),
                             cuda_graphs=options.get("cuda_graphs", True),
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
    parser.add_argument("--max-batch-tokens", type=int, default=1152)
    parser.add_argument("--prefill-tokens", type=int, default=1024)
    parser.add_argument("--min-prefill-chunk", type=int, default=128)
    parser.add_argument("--max-seqs", type=int, default=96)
    parser.add_argument("--kv-gib", type=float, default=None)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    args = parser.parse_args(engine_args)
    return {"page_size": args.page_size, "max_batch_tokens": args.max_batch_tokens,
            "prefill_tokens": args.prefill_tokens, "max_seqs": args.max_seqs,
            "kv_gib": args.kv_gib, "warmup": not args.no_warmup,
            "min_prefill_chunk": args.min_prefill_chunk,
            "cuda_graphs": not args.no_cuda_graphs}


def timer():
    start = time.perf_counter()
    return lambda: (time.perf_counter() - start) * 1000.0
