# Decisions: scratch (muse-glimmer)

**Owner** marks decisions by the experiment owner. **Agent** marks routine,
reversible execution choices. Newest entries go at the bottom.

## Milestones

| Milestone | UTC time | Commit | Evidence |
| --- | --- | --- | --- |
| Arm created | 2026-11-27 06:04 | f1a0436 | repo init |
| First correct output | | | |
| Benchmark-ready server | | | |

## Run accounting

Session start 2026-11-27 06:11 UTC, `ARENA_DEADLINE_UTC` 2026-11-27 12:11 UTC.
Budget: 90 USD for this arm, 6 wall hours. All GPU work runs in Modal
environment `muse-glimmer-scratch` on `H100:1`.

| Modal run | Purpose | GPU minutes (approx) | Notes |
| --- | --- | --- | --- |
| `muse-download` | stage checkpoint + drafter into volume `muse-weights` | 0 (CPU) | 60.25 GiB staged |
| `muse-volcheck` | verify staged files | 0 (CPU) | |
| `environment_report` | confirm pinned stack on H100 | ~4 | image build + import check |

## Log

### 2026-11-27 06:11 UTC — **Agent** — orientation

Read `AGENTS.md`, `/shared/protocol.md`, `/shared/briefs/scratch.md`, the pinned
grader in `/shared/bench/muse_grader` and `/shared/fixtures/development-smoke.json`.
No local GPU in the arm container, so every measurement runs on Modal H100.

Derived the serving contract from the grader rather than from prose:

* `POST /v1/completions`, HTTP 200, `text/event-stream`, model alias
  `muse-grading`.
* The echoed `prompt_token_ids` must appear before any generated token; a
  prompt-only event is accepted, so we send it the moment the request is
  accepted and keep the first-token event small.
* Streamed text must equal `decode(prompt + visible) - decode(prompt)` under the
  pinned tokenizer with `skip_special_tokens=True` and
  `clean_up_tokenization_spaces=False`; a `stop` finish keeps the stop token in
  `token_ids` but omits it from the text.
* `grader.normalized_latency` requires
  `arrival <= dispatch <= sent < first <= last <= done`, so the first event
  carrying `token_ids` sets time to first token.

### 2026-11-27 06:20 UTC — **Agent** — architecture read from the pinned reference

Took the Muse Glimmer geometry from the checkpoint config and the transformers
`muse_glimmer` model code (allowed as a read/run test reference, never in the
serving path). What drives the implementation:

* 52 decoder layers, hidden 6656, intermediate 19968, 32 query heads and 2 KV
  heads of 128 — so grouped-query attention with a 16:1 ratio.
* `layer_types` repeats three `sliding_attention` layers (window 2048) then one
  `full_attention` layer, 13 times. `layer_rope_theta` is 500000 on every
  sliding layer and **0 on every full layer**: the full-attention layers are
  NoPE. The engine asserts both facts at load.
* Sliding mask is `kv_idx > q_idx - 2048`, i.e. 2048 keys including self, which
  is FlashInfer `window_left = 2047`.
* Attention has QK RMS norm (weightless, per head), queries scaled by
  `qk_scale_factor = 3.87`, softmax scale `head_dim ** -0.5`, and a sigmoid
  gate `attn * sigmoid(gate_proj(h))` before `o_proj`.
* Norm placement is pre **and** post: `h = h + post_norm(f(pre_norm(h)))`, with
  `rms_norm_eps = 1e-5` on the pre-norms and `post_norm_eps = 1e-8` on the
  post-norms. Layer norms are "centered" (scale `1 + w`); the embedding norm,
  QK norm and final norm are plain (`w`, or weightless).
* Vision tower, adapter and projection (3.84 GiB of the 59.55 GiB checkpoint)
  are never loaded: the grader only ever sends text token IDs.

### 2026-11-27 06:35 UTC — **Agent** — engine design decisions

* **Two KV pools, one page table each.** Full-attention layers (13) get a pool
  that grows with the sequence; sliding layers (39) get a pool that only
  retains pages still reachable by a 2048-token window. Dropping unreachable
  pages is sound because sliding-window masking depends only on the distance
  between query and key, so handing the kernel a page list that starts
  part-way into the sequence is equivalent to handing it the whole sequence.
  Without this split a single 16k-token request would pin 639 MiB of sliding
  KV instead of ~82 MiB.
* **FlashInfer for paged attention** (allowed kernel library), with separate
  prefill and decode wrappers per pool. Planning tensors are passed as pinned
  host tensors because `plan()` copies them to the host; passing device
  tensors would make every step block on queued GPU work.
* **Own Triton kernels for everything else** (norms, QK-norm+RoPE, SwiGLU,
  attention gate, KV scatter, embedding). Triton compiles in seconds and lets
  the rounding match the reference where it matters.
* **Fused projections**: `q|k|v|attn_gate` become one GEMM (all four read the
  same normalized hidden state) and `gate|up` become one GEMM, cutting the
  per-layer GEMM count from 8 to 4.
* **Fused norm chain**: `residual += post_norm(delta); next = pre_norm(residual)`
  is one kernel, because one Triton program holds the whole row in registers.
  Two norm kernels per layer instead of four.
* **Greedy sampling skips `output_multiplier` and the tanh logit softcap.**
  Both are strictly increasing scalar maps, so neither can move the arg-max;
  skipping them avoids a 202048-wide elementwise pass per step. Recorded
  because it is a deliberate deviation from the reference's arithmetic.
* **Numerics policy**: reductions in float32, and intermediates rounded back to
  bfloat16 exactly where the reference rounds (after QK norm, after the query
  scale, after SiLU, after each norm). RoPE `cos`/`sin` tables are
  materialized in bfloat16 like the reference, since that is a large shared
  quantization we can match bit-for-bit rather than merely approximate.
* **Mixed prefill/decode steps.** Every running sequence with a pending token
  joins each step and the leftover token budget goes to prompt chunks, so
  decodes are not stalled behind a prefill. A decode-only step uses
  FlashInfer's decode wrapper; anything ragged uses the prefill wrapper.
* **Preemption by recompute** as the out-of-pages safety valve. Replaying
  `prompt + already-streamed tokens` reproduces the evicted cache state under
  greedy decoding, and the grader scores each token against the reference on
  the prefix the server actually produced.
* **No cross-request prefix reuse in this build.** Within-request caching is
  the normal paged KV cache. See the dedicated note below.
