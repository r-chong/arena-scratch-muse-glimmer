"""Exercise the paths a short development workload never reaches.

Three things can only be checked deliberately: a prompt at the protocol's
16384-token limit (which drives sliding-window page eviction across hundreds of
pages and many prefill chunks), generation long enough that total length
exceeds the prompt limit, and KV exhaustion, which is the only path that
triggers preempt-and-recompute.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time


def run(checkpoint: str, engine_args: list[str], *, kv_gib: float | None = None) -> dict:
    sys.path.insert(0, "/root")
    return asyncio.run(_run(checkpoint, engine_args, kv_gib))


async def _collect(session, endpoint, prompt, max_tokens, stop_ids=(200001, 200008)):
    payload = {"model": "muse-grading", "prompt": list(prompt), "n": 1, "temperature": 0,
               "stream": True, "max_tokens": max_tokens, "add_special_tokens": False,
               "skip_special_tokens": True, "stop_token_ids": list(stop_ids),
               "return_token_ids": True, "stream_options": {"include_usage": True}}
    tokens, text, finish, usage, echoed = [], [], None, None, None
    started = time.perf_counter()
    first = None
    async with session.post(endpoint, json=payload) as response:
        if response.status != 200:
            return {"error": f"HTTP {response.status}", "body": (await response.text())[:300]}
        async for raw in response.content:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if body == b"[DONE]":
                break
            event = json.loads(body)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("prompt_token_ids") is not None:
                    echoed = choice["prompt_token_ids"]
                ids = choice.get("token_ids") or []
                if ids and first is None:
                    first = time.perf_counter() - started
                tokens.extend(ids)
                text.append(choice.get("text", ""))
                finish = choice.get("finish_reason") or finish
    return {"tokens": len(tokens), "token_ids": tokens, "text": "".join(text),
            "finish_reason": finish, "usage": usage,
            "prompt_echo_matches": echoed == list(prompt),
            "ttft_s": round(first, 3) if first else None,
            "total_s": round(time.perf_counter() - started, 2)}


async def _run(checkpoint, engine_args, kv_gib):
    import aiohttp
    from transformers import AutoTokenizer

    from scripts.serve_local import Harness, options_from, spec_report

    started = time.time()
    timeline = []

    def log(message):
        timeline.append(f"{time.time() - started:7.2f}s {message}")
        print(f"[{time.time() - started:7.2f}s] {message}", flush=True)

    options = options_from(engine_args)
    if kv_gib is not None:
        options["kv_gib"] = kv_gib
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                              trust_remote_code=False)
    harness = Harness(checkpoint, options, log=log)
    await harness.start()
    report = {"options": options, "kv": harness.model.cache.describe(), "checks": {}}

    filler = ("The calibration log for bench seven records the ambient temperature, "
              "the supply voltage and the instrument serial number for every run. ")
    long_text = ("Read the following archive and answer at the end.\n"
                 + filler * 1400 + "\nWhich bench number does the archive name?")
    long_ids = tokenizer(tokenizer.apply_chat_template(
        [{"role": "user", "content": long_text}], tokenize=False,
        add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    long_ids = list(long_ids)[:16384]
    log(f"maximum-length prompt is {len(long_ids)} tokens")

    short_ids = list(tokenizer(tokenizer.apply_chat_template(
        [{"role": "user", "content": "Count from one to twenty in words."}],
        tokenize=False, add_generation_prompt=True),
        add_special_tokens=False)["input_ids"])

    async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=1800),
            connector=aiohttp.TCPConnector(limit=0)) as session:
        row = await _collect(session, harness.endpoint, long_ids, 64)
        report["checks"]["max_length_prompt"] = {
            "prompt_tokens": len(long_ids), **{k: v for k, v in row.items()
                                               if k not in ("token_ids", "text")},
            "text_head": row.get("text", "")[:120]}
        log(f"16k prompt: {report['checks']['max_length_prompt']}")

        # A generation that runs far past the sliding window, with no stop ids
        # so it is forced to the token cap.
        row = await _collect(session, harness.endpoint, short_ids, 3000, stop_ids=(2_000_000,))
        report["checks"]["long_generation"] = {
            k: v for k, v in row.items() if k not in ("token_ids", "text")}
        report["checks"]["long_generation"]["text_tail"] = row.get("text", "")[-120:]
        log(f"3000-token generation: {report['checks']['long_generation']}")

        # Many maximum-length prompts at once: forces page pressure and, with a
        # small --kv-gib, the preempt-and-recompute path.
        rows = await asyncio.gather(*[
            _collect(session, harness.endpoint, long_ids[:8192], 160) for _ in range(12)])
        report["checks"]["concurrent_long"] = {
            "n": len(rows),
            "errors": [r for r in rows if "error" in r],
            "finishes": sorted({r.get("finish_reason") for r in rows}),
            "token_counts": sorted({r.get("tokens") for r in rows}),
            "echo_ok": all(r.get("prompt_echo_matches") for r in rows),
            "identical_outputs": len({tuple(r.get("token_ids") or ()) for r in rows}) == 1,
        }
        log(f"12 concurrent 8k prompts: {report['checks']['concurrent_long']}")

    report["engine"] = dict(harness.engine.stats)
    report["speculation"] = spec_report(harness)
    report["free_pages"] = {"full": harness.engine.cache.alloc_full.n_free,
                            "slide": harness.engine.cache.alloc_slide.n_free}
    report["timeline"] = timeline
    await harness.stop()
    return report
