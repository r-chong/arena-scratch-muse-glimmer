"""Micro-benchmark the engine's step costs to locate the real headroom.

Reports achieved HBM bandwidth for decode steps (which must read all 51.96 GiB
of weights) and achieved BF16 throughput for prefill steps (which are
GEMM-bound), plus a per-stage breakdown of one prefill step.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time


WEIGHT_BYTES = None
MATMUL_PARAMS = None


def run(checkpoint: str, engine_args: list[str]) -> dict:
    sys.path.insert(0, "/root")
    return asyncio.run(_run(checkpoint, engine_args))


async def _run(checkpoint, engine_args):
    import torch

    from scripts.serve_local import Harness, options_from
    from museengine.scheduler import Sequence

    started = time.time()
    timeline = []

    def log(message):
        timeline.append(f"{time.time() - started:7.2f}s {message}")
        print(f"[{time.time() - started:7.2f}s] {message}", flush=True)

    options = options_from(engine_args)
    harness = Harness(checkpoint, options, log=log)
    await harness.start()
    model, engine = harness.model, harness.engine
    cfg = model.cfg
    device = model.device

    weight_bytes = sum(t.numel() * t.element_size() for t in (
        [model.weights.embed, model.weights.lm_head, model.weights.final_norm]
        + [x for layer in model.weights.layers
           for x in (layer.qkvg, layer.o, layer.gate_up, layer.down,
                     layer.input_norm, layer.post_attn_norm,
                     layer.pre_ff_norm, layer.post_ff_norm)]))
    # Parameters touched by a GEMM, i.e. everything but the embedding table.
    matmul_params = sum(t.numel() for layer in model.weights.layers
                        for t in (layer.qkvg, layer.o, layer.gate_up, layer.down))
    matmul_params += model.weights.lm_head.numel()

    def time_steps(seqs, repeats, label):
        samples = []
        for index in range(repeats + 2):
            step, members = engine.build_step()
            if step is None:
                break
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            if step.padded_to is not None:
                out = model.replay(step.padded_to)
            else:
                out, _ = model.forward(step)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - tick
            host = engine._out_host[:out.numel()]
            host.copy_(out, non_blocking=False)
            engine._commit(members, host.tolist())
            if index >= 2:
                samples.append(elapsed)
            detail = (step.n_tokens, step.n_seqs, step.padded_to, step.decode_only)
        for seq in list(seqs):
            engine.abort(seq)
        engine.waiting.clear()
        if not samples:
            return None
        return {"label": label, "median_ms": round(1000 * statistics.median(samples), 3),
                "min_ms": round(1000 * min(samples), 3), "n": len(samples),
                "shape": detail}

    results = []
    # Pure decode at several batch sizes: context long enough that the paged
    # reads matter but short enough to fit many sequences.
    for batch in (1, 4, 8, 16, 32, 64, 96):
        if batch > options["max_seqs"]:
            continue
        seqs = []
        for index in range(batch):
            seq = Sequence(rid=f"prof-dec-{batch}-{index}", prompt=[1] * 512,
                           max_tokens=64, stop_ids=frozenset(), arrived=0.0)
            seqs.append(seq)
            engine.submit(seq)
        # Finish the prefills first so the timed steps are decode-only.
        while any(s.pending > 1 for s in engine.running) or engine.waiting:
            step, members = engine.build_step()
            if step is None:
                break
            out, _ = (model.replay(step.padded_to), None) if step.padded_to is not None \
                else model.forward(step)
            torch.cuda.synchronize(device)
            host = engine._out_host[:out.numel()]
            host.copy_(out, non_blocking=False)
            engine._commit(members, host.tolist())
        row = time_steps(seqs, 6, f"decode{batch}")
        if row:
            row["tokens_per_s"] = round(batch / (row["median_ms"] / 1000), 1)
            row["gib_per_s"] = round(weight_bytes / 2 ** 30 / (row["median_ms"] / 1000), 1)
            row["pct_of_3350_gb_s"] = round(
                100 * (weight_bytes / 1e9) / (row["median_ms"] / 1000) / 3350, 1)
            results.append(row)
            log(f"{row['label']}: {row['median_ms']} ms  {row['gib_per_s']} GiB/s weights "
                f"({row['pct_of_3350_gb_s']}% of HBM peak)")

    # Pure prefill chunks.
    for chunk in (256, 512, 1024, 2048):
        if chunk > options["max_batch_tokens"]:
            continue
        samples = []
        for repeat in range(4):
            seq = Sequence(rid=f"prof-pre-{chunk}-{repeat}", prompt=[1] * chunk,
                           max_tokens=1, stop_ids=frozenset(), arrived=0.0)
            engine.submit(seq)
            step, members = engine.build_step()
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            out, _ = model.forward(step)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - tick
            host = engine._out_host[:out.numel()]
            host.copy_(out, non_blocking=False)
            engine._commit(members, host.tolist())
            engine.abort(seq)
            if repeat >= 1:
                samples.append(elapsed)
        median = statistics.median(samples)
        flops = 2 * matmul_params * chunk
        row = {"label": f"prefill{chunk}", "median_ms": round(1000 * median, 3),
               "tokens_per_s": round(chunk / median, 1),
               "tflops": round(flops / median / 1e12, 1)}
        results.append(row)
        log(f"{row['label']}: {row['median_ms']} ms  {row['tokens_per_s']} tok/s  "
            f"{row['tflops']} TFLOP/s")

    await harness.stop()
    return {"weight_gib": round(weight_bytes / 2 ** 30, 2),
            "matmul_params_b": round(matmul_params / 1e9, 2),
            "options": options, "results": results, "timeline": timeline}
