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

**Speculation on**:

```
python -m museengine.server --model "$CHECKPOINT" --port 8000 \
    --speculation on --drafter "$DRAFTER" --num-speculative-tokens 15 \
    --prefix-cache off
```

See `SUBMISSION.md` for what `--speculation on` does in this build, the
cross-request prefix reuse answer, and the measured numbers behind both.

## Layout

| Path | What it is |
| --- | --- |
| `museengine/config.py` | model geometry parsed from the checkpoint config |
| `museengine/weights.py` | loads the text decoder into fused GPU buffers |
| `museengine/kernels.py` | Triton norms, QK-norm+RoPE, SwiGLU, gate, KV scatter |
| `museengine/attention.py` | Triton paged grouped-query attention |
| `museengine/kvcache.py` | two-pool paged cache and page allocator |
| `museengine/model.py` | the decoder forward pass and greedy sampler |
| `museengine/scheduler.py` | continuous batching, chunked prefill, preemption |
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
```
