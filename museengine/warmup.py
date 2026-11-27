"""Compile and prime every kernel shape the serving loop will use.

Triton and FlashInfer both compile on first use.  Doing that lazily would put
minutes of JIT on the first scored request, so the server drives synthetic
batches through the real scheduler before it starts listening.
"""

from __future__ import annotations

import time

import torch

from .scheduler import Sequence


def _drive(engine, log, prompt_len: int, batch: int, steps: int, label: str):
    started = time.perf_counter()
    seqs = []
    for index in range(batch):
        seq = Sequence(rid=f"warmup-{label}-{index}", prompt=[1] * prompt_len,
                       max_tokens=steps + 1, stop_ids=frozenset(), arrived=0.0)
        seqs.append(seq)
        engine.submit(seq)
    done = 0
    while done < steps + 1:
        step, members = engine.build_step()
        if step is None:
            break
        tokens, _ = engine.model.forward(step, engine.capture_layers)
        host = engine._out_host[:tokens.numel()]
        host.copy_(tokens, non_blocking=False)
        torch.cuda.synchronize(engine.model.device)
        engine._commit(members, host.tolist())
        if engine.spec_tokens:
            engine.speculate()
        done += 1
    for seq in list(seqs):
        engine.abort(seq)
    engine.waiting.clear()
    log(f"warmup {label}: prompt={prompt_len} batch={batch} "
        f"in {time.perf_counter() - started:.1f}s")


def warm_up(model, engine, log=print):
    started = time.perf_counter()
    budget = engine.max_batch_tokens
    # A long ragged prefill, a short one, then pure-decode batches of several
    # sizes: between them these cover both FlashInfer plans and every Triton
    # specialization the serving loop reaches.
    _drive(engine, log, prompt_len=max(budget * 2, 64), batch=1, steps=2, label="chunked-prefill")
    _drive(engine, log, prompt_len=17, batch=3, steps=3, label="short-prefill")
    for batch in (1, 8, min(32, engine.max_seqs), min(engine.max_seqs, budget)):
        if batch < 1:
            continue
        _drive(engine, log, prompt_len=9, batch=batch, steps=2, label=f"decode{batch}")
    if engine.spec_tokens:
        # Drafting and block verification have their own kernel shapes; drive
        # enough steps that every drafted block is also verified.
        for batch in sorted({1, 2, min(8, engine.spec_max_batch),
                             engine.spec_max_batch} - {0}):
            _drive(engine, log, prompt_len=11, batch=batch, steps=6,
                   label=f"spec{batch}")
        engine.stats_spec.update({"rounds": 0, "drafted": 0, "accepted": 0,
                                  "blocks": 0, "slot_misses": 0})
    engine.stats.update({"steps": 0, "prefill_tokens": 0, "decode_tokens": 0,
                         "preemptions": 0, "requests": 0, "finished": 0,
                         "step_seconds": 0.0, "max_running": 0})
    free, total = torch.cuda.mem_get_info(model.device)
    log(f"warmup complete in {time.perf_counter() - started:.1f}s; "
        f"GPU free {free / 2 ** 30:.2f} of {total / 2 ** 30:.2f} GiB")
