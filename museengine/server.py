"""OpenAI-shaped streaming completions server for the Muse grader.

Serves ``POST /v1/completions`` as ``text/event-stream``: the prompt token IDs
are echoed in their own event as soon as the request is accepted, each
generated token goes out as its own event, and the finishing event carries the
finish reason and usage, followed by ``data: [DONE]``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import time
import uuid

from pathlib import Path

from aiohttp import web

from .detokenize import Detokenizer
from .model import MuseModel
from .scheduler import Engine, Sequence

DEFAULT_STOP_IDS = (200001, 200008)


def _event(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def _prompt_event(request_id: str, model: str, created: int, prompt: list[int]) -> bytes:
    # Built by hand: a 16k-token prompt echo is the largest payload we emit and
    # json.dumps on a list of ints is the slow part of it.
    head = (f'data: {{"id":"{request_id}","object":"text_completion","created":{created},'
            f'"model":"{model}","choices":[{{"index":0,"text":"","prompt_token_ids":[').encode()
    body = ",".join(map(str, prompt)).encode()
    return head + body + b']}]}\n\n'


class Server:
    def __init__(self, engine: Engine, tokenizer, *, model_name: str,
                 stop_ids=DEFAULT_STOP_IDS, max_model_len=16384, log=print):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.stop_ids = tuple(stop_ids)
        self.max_model_len = max_model_len
        self.log = log
        self.started = time.time()

    # ------------------------------------------------------------- endpoints #
    async def health(self, _request):
        return web.json_response({"status": "ok", "uptime_s": round(time.time() - self.started, 1)})

    async def metrics(self, _request):
        stats = dict(self.engine.stats)
        stats["running"] = len(self.engine.running)
        stats["waiting"] = len(self.engine.waiting)
        stats["free_full_pages"] = self.engine.cache.alloc_full.n_free
        stats["free_slide_pages"] = self.engine.cache.alloc_slide.n_free
        if stats["steps"]:
            stats["mean_step_ms"] = round(1000 * stats["step_seconds"] / stats["steps"], 3)
        if self.engine.spec_tokens:
            spec = dict(self.engine.stats_spec)
            if spec["drafted"]:
                spec["acceptance"] = round(spec["accepted"] / spec["drafted"], 4)
            if spec["blocks"]:
                spec["tokens_per_block"] = round(
                    1 + spec["accepted"] / spec["blocks"], 3)
            spec["free_slots"] = self.engine.drafter.slots.n_free
            stats["speculation"] = spec
        return web.json_response(stats)

    async def models(self, _request):
        return web.json_response({"object": "list", "data": [
            {"id": self.model_name, "object": "model", "owned_by": "arena"}]})

    async def completions(self, request: web.Request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": {"message": "invalid JSON body"}}, status=400)
        try:
            prompt = self._prompt_ids(body)
            max_tokens = int(body.get("max_tokens") or 16)
            if max_tokens < 1:
                raise ValueError("max_tokens must be positive")
            if not prompt:
                raise ValueError("prompt must be a non-empty token array")
            if len(prompt) + max_tokens > self.max_model_len * 2 + 64:
                raise ValueError("prompt plus max_tokens exceeds the model context")
        except (KeyError, TypeError, ValueError) as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=400)

        raw_stop = body.get("stop_token_ids")
        stop_ids = frozenset(raw_stop if raw_stop else self.stop_ids)
        if not body.get("stream", False):
            return web.json_response(
                {"error": {"message": "this server only implements stream=true"}}, status=400)

        request_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        seq = Sequence(rid=request_id, prompt=prompt, max_tokens=max_tokens,
                       stop_ids=stop_ids, arrived=time.perf_counter())
        seq.queue = asyncio.Queue()

        response = web.StreamResponse(status=200, headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })
        response.enable_chunked_encoding()
        await response.prepare(request)
        transport = request.transport
        if transport is not None:
            try:
                transport.get_extra_info("socket").setsockopt(
                    socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except (AttributeError, OSError):
                pass

        await response.write(_prompt_event(request_id, self.model_name, created, prompt))
        self.engine.submit(seq)
        detok = Detokenizer(self.tokenizer, prompt)
        head = (f'data: {{"id":"{request_id}","object":"text_completion","created":{created},'
                f'"model":"{self.model_name}","choices":[{{"index":0,').encode()
        aborted = False
        try:
            while True:
                token, finish = await seq.queue.get()
                if token is None:
                    # The engine failed this sequence.  There is no valid
                    # completion to finish, so end the stream without a
                    # terminator rather than inventing one.
                    aborted = True
                    self.log(f"{request_id} aborted after "
                             f"{len(seq.output)} tokens: {finish}")
                    break
                visible = "" if finish == "stop" else detok.feed((token,))
                parts = [head, b'"text":', json.dumps(visible).encode(),
                         b',"token_ids":[', str(token).encode(), b']']
                if finish is None:
                    parts.append(b',"finish_reason":null}]}\n\n')
                else:
                    total = len(prompt) + len(seq.output)
                    parts.append(
                        f',"finish_reason":"{finish}"}}],"usage":{{"prompt_tokens":{len(prompt)},'
                        f'"completion_tokens":{len(seq.output)},"total_tokens":{total}}}}}\n\n'
                        .encode())
                await response.write(b"".join(parts))
                if finish is not None:
                    break
            if not aborted:
                await response.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            self.engine.abort(seq)
            raise
        finally:
            if not seq.done:
                self.engine.abort(seq)
        await response.write_eof()
        return response

    def _prompt_ids(self, body) -> list[int]:
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            add_special = bool(body.get("add_special_tokens", False))
            return list(self.tokenizer(prompt, add_special_tokens=add_special)["input_ids"])
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], list):
            raise ValueError("batched prompts are not supported; send n=1 with one prompt")
        if not isinstance(prompt, list) or not all(isinstance(t, int) for t in prompt):
            raise ValueError("prompt must be a token-ID array or a string")
        return list(prompt)

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 2 ** 20)
        app.router.add_post("/v1/completions", self.completions)
        app.router.add_get("/health", self.health)
        app.router.add_get("/metrics", self.metrics)
        app.router.add_get("/v1/models", self.models)
        app.on_startup.append(self._start_engine)
        app.on_cleanup.append(self._stop_engine)
        return app

    async def _start_engine(self, app):
        app["engine_task"] = asyncio.create_task(self.engine.run())

    async def _stop_engine(self, app):
        self.engine.close()
        task = app.get("engine_task")
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("museengine.server", description=__doc__)
    parser.add_argument("--model", required=True,
                        help="checkpoint directory (config.json + safetensors + tokenizer)")
    parser.add_argument("--served-model-name", default="muse-grading")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--max-batch-tokens", type=int, default=640)
    parser.add_argument("--prefill-tokens", type=int, default=512)
    parser.add_argument("--min-prefill-chunk", type=int, default=128)
    parser.add_argument("--max-seqs", type=int, default=96)
    parser.add_argument("--kv-gib", type=float, default=None)
    parser.add_argument("--kv-fraction", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--speculation", choices=("off", "on"), default="off")
    parser.add_argument("--drafter", default=None, help="DFlash assistant checkpoint directory")
    parser.add_argument("--num-speculative-tokens", type=int, default=15)
    parser.add_argument("--spec-slots", type=int, default=16,
                        help="sequences that can hold a drafter context cache at once")
    parser.add_argument("--spec-max-batch", type=int, default=None,
                        help="most blocks drafted in one round (defaults to --spec-slots)")
    parser.add_argument("--spec-reserve-prefill", choices=("off", "on"), default="on",
                        help="draft only with token budget prefill is not using")
    parser.add_argument("--prefix-cache", choices=("off", "on"), default="off")
    parser.add_argument("--warmup", choices=("off", "on"), default="on")
    parser.add_argument("--cuda-graphs", choices=("off", "on"), default="on")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.time()

    def log(message):
        print(f"[{time.time() - started:7.2f}s] {message}", flush=True)

    if args.prefix_cache == "on":
        raise SystemExit(
            "this build has no cross-request prefix reuse; launch with --prefix-cache off. "
            "Within-request KV caching is always on.")
    speculating = args.speculation == "on"
    if speculating:
        if not args.drafter:
            raise SystemExit("--speculation on requires --drafter")
        if not Path(args.drafter).is_dir():
            raise SystemExit(f"drafter checkpoint not found: {args.drafter}")
        if args.num_speculative_tokens < 1:
            raise SystemExit("--num-speculative-tokens must be at least 1 "
                             "with --speculation on")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                              trust_remote_code=False)
    log("tokenizer ready")
    spec_batch = min(args.spec_max_batch or args.spec_slots, args.spec_slots)
    reserve_gib = 1.0
    if speculating:
        from .config import DrafterConfig, MuseConfig
        from .drafter import estimate_bytes

        reserve_gib = 1.0 + estimate_bytes(
            DrafterConfig.from_checkpoint(args.drafter), args.spec_slots, spec_batch,
            MuseConfig.from_checkpoint(args.model).vocab_size) / 2 ** 30
        log(f"reserving {reserve_gib:.2f} GiB outside the KV cache for the drafter")
    # Verifying a block needs one logit row per block slot, so a speculating
    # step asks for many more rows than a plain decode step.
    logit_rows = max(args.max_seqs, spec_batch * 16 + args.max_seqs) if speculating \
        else args.max_seqs
    model = MuseModel(args.model, args.device, page_size=args.page_size,
                      max_batch_tokens=args.max_batch_tokens, max_seqs=args.max_seqs,
                      kv_fraction=args.kv_fraction, kv_gib=args.kv_gib,
                      max_logit_rows=min(logit_rows, args.max_batch_tokens),
                      max_total_len=2 * args.max_model_len + 64, log=log,
                      reserve_gib=reserve_gib)
    drafter = None
    if speculating:
        from .drafter import Drafter

        drafter = Drafter(args.drafter, model, slots=args.spec_slots,
                          max_batch=spec_batch, log=log)
    engine = Engine(model, max_batch_tokens=args.max_batch_tokens,
                    prefill_tokens=args.prefill_tokens, max_seqs=args.max_seqs,
                    min_prefill_chunk=args.min_prefill_chunk,
                    cuda_graphs=args.cuda_graphs == "on",
                    log=log, drafter=drafter,
                    spec_tokens=args.num_speculative_tokens if drafter else 0,
                    spec_max_batch=spec_batch,
                    spec_reserve_prefill=args.spec_reserve_prefill == "on")
    if args.warmup == "on":
        from .warmup import warm_up

        warm_up(model, engine, log=log)
    engine.capture_graphs()
    server = Server(engine, tokenizer, model_name=args.served_model_name,
                    max_model_len=args.max_model_len, log=log)
    log(f"serving {args.served_model_name} on {args.host}:{args.port} "
        f"(speculation {args.speculation}"
        + (f", DFlash block {engine.spec_tokens + 1} reading "
           f"{engine.spec_tokens} draft tokens, {args.spec_slots} slots"
           if engine.spec_tokens else "")
        + f", cross-request prefix reuse off, cuda graphs {args.cuda_graphs})")
    web.run_app(server.build_app(), host=args.host, port=args.port,
                print=None, access_log=None, shutdown_timeout=5.0)


if __name__ == "__main__":
    main()
