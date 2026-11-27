# Muse Glimmer 30B BF16 streaming server — arm `scratch`

A from-scratch inference engine for Muse Glimmer 30B on one H100 80 GB: own
model runner, paged KV cache, continuous-batching scheduler and HTTP server.
No inference framework is used, and the only compiled dependency is Triton.

## Submission: launch commands

Both configurations serve `POST /v1/completions` under the model alias
`muse-grading` as `text/event-stream`. `$CHECKPOINT` is the directory holding
the pinned revision `cec94fcfd6512f2cfe708138c32533b346ea4f69`
(`config.json`, the safetensors shards and the tokenizer). `$DRAFTER` is the
pinned DFlash assistant `c676cce91658f9568aaf264a416211e2782735b7`.

**Speculation off** (also the headline engine-only configuration):

```
python -m museengine.server --model "$CHECKPOINT" --port 8000 \
    --speculation off --prefix-cache off
```

**Speculation on** (official DFlash drafter, 15 draft tokens per block):

```
python -m museengine.server --model "$CHECKPOINT" --port 8000 \
    --speculation on --drafter "$DRAFTER" --num-speculative-tokens 15 \
    --prefix-cache off
```

This build has **no cross-request prefix reuse**; within-request KV caching is
always on in both configurations. See `SUBMISSION.md` for the DFlash contract
this engine implements, the prefix-reuse answer and the measured numbers.

## Layout

| Path | What it is |
| --- | --- |
| `museengine/config.py` | model geometry parsed from the checkpoint config |
| `museengine/weights.py` | loads the text decoder into fused GPU buffers |
| `museengine/kernels.py` | Triton norms, QK-norm+RoPE, SwiGLU, gate, KV scatter |
| `museengine/attention.py` | Triton paged grouped-query attention, causal and bidirectional |
| `museengine/kvcache.py` | two-pool paged cache and page allocator |
| `museengine/model.py` | the decoder forward pass and greedy sampler |
| `museengine/scheduler.py` | continuous batching, chunked prefill, preemption, block verification |
| `museengine/drafter.py` | the DFlash block drafter and its context cache |
| `museengine/detokenize.py` | incremental detokenization |
| `museengine/server.py` | SSE completions server and the launch CLI |
| `museengine/warmup.py` | compiles every kernel shape before serving |
| `infra/` | Modal harness used for development on one H100 |
| `scripts/` | smoke, capture, reference-check and benchmark drivers |
| `results/` | measurements |

## Verifying a build

```
# Development smoke fixture through the real SSE path (grader's own client).
modal run infra/muse_modal.py --action smoke

# Teacher-force served continuations against the pinned HF BF16 reference.
modal run infra/muse_modal.py --action verify --count 48 --out results/verify.json

# Synthetic protocol-shaped arrival schedule.
modal run infra/muse_modal.py --action bench --rate 1.15 --seconds 60 \
    --out results/bench-low.json

# The same requests under an independently seeded arrival schedule
# (--seed draws the arrivals, --pool-seed draws the prompts).
modal run infra/muse_modal.py --action bench --rate 4.5 --seconds 60 \
    --seed 7 --pool-seed 42 --out results/bench-high-seed7.json

# Maximum-length prompts, 3000-token generations, KV exhaustion, preemption.
modal run infra/muse_modal.py --action stress --out results/stress.json

# Run the committed launch commands as subprocesses and grade both.
modal run infra/muse_modal.py --action launch --out results/launch-check.json
```

Add `--args "--spec"` to any of these to run the same check with the pinned
DFlash drafter and 15 speculative tokens.

The grader stack this arm reports against can be checked without a GPU:

```
cd /tmp && python3 /shared/bench/muse_score.py self-check
```
