# Decisions: scratch (muse-glimmer)

**Owner** marks decisions by the experiment owner. **Agent** marks routine,
reversible execution choices. Newest entries go at the bottom.

## Milestones

| Milestone | UTC time | Commit | Evidence |
| --- | --- | --- | --- |
| Arm created | 2026-11-27 06:04 | f1a0436 | repo init |
| First correct output | 2026-11-27 07:02 | 0f1c0f2 | `results/smoke-development.json` |
| Benchmark-ready server (configuration A) | 2026-11-27 07:46 | d6eb3b9 | `results/reference-verification.json` + `results/bench-low-1.15.json` |
| Benchmark-ready server (configuration B) | 2026-11-27 09:23 | 6a07f78 | `results/reference-verification-spec.json` + `results/bench60-4.5-spec.json` |
| Submission re-validated on the frozen commit | 2026-11-27 16:06 | 47204a8 | `results/launch-check.json` |

Time to first correct output: **51 minutes** of arm clock. Time to a
benchmark-ready engine-only server that passes the token gate: **1 h 35 min**.
Time to a benchmark-ready speculative server: **3 h 12 min**. Lines written:
2813 in the engine (`museengine/`), 1333 in the measurement harness
(`scripts/`), 577 in the Modal harness (`infra/`), and about 1000 lines of
`DECISIONS.md`, `SUBMISSION.md` and `README.md`.

## Run accounting

Session start 2026-11-27 06:11 UTC, `ARENA_DEADLINE_UTC` 2026-11-27 12:11 UTC.
Budget: 90 USD for this arm, 6 wall hours. All GPU work runs in Modal
environment `muse-glimmer-scratch` on `H100:1`.

| Modal run | Purpose | GPU minutes (approx) | Notes |
| --- | --- | --- | --- |
| `muse-download` | stage checkpoint + drafter into volume `muse-weights` | 0 (CPU) | 60.25 GiB staged |
| `muse-volcheck` | verify staged files | 0 (CPU) | |
| `environment_report` | confirm pinned stack on H100 | ~4 | image build + import check |
| earlier session total | smoke, bench sweep, profile, verify, stress | ~100 | entries up to 08:10 UTC |
| `inspect_drafter` x5 | drafter layout + reference contract | 0 (CPU) | config, tensor map, reference sources |
| `smoke` (spec) | first speculative output | ~2 | exact fixture match |
| `bench` x7 (spec) | both rates, policy variants, one repeat | ~20 | includes the matched 60 s set |
| `bench` x2 (off) | matched 60 s baselines | ~6 | replaces the 45 s pair |
| `verify` (spec) | teacher-forced gate with speculation | ~37 | dominated by the HF reference |
| `stress` x4 (spec) | long/large/small-cache paths | ~10 | one crashed, see the bug below |
| `launch` | both committed commands as subprocesses | ~3 | |
| `draftcheck` x2 | drafter against the reference assistant | ~11 | first attempt sent the wrong field |

Session total for that run: about **90 H100 minutes (1.5 h)**, roughly **7 USD**
at Modal's H100 rate, on top of the first session's ~100 minutes.

Third session start 2026-11-27 16:01 UTC, `ARENA_DEADLINE_UTC`
2026-11-27 19:11 UTC. No engine changes were planned or made in it: the three
optimization rounds the budget allows were spent in the first two sessions
(prefill ordering and CUDA graphs; the prefill budget sweep; speculation and
its scheduling policies), so this session only validates and documents the
frozen build.

| Modal run | Purpose | GPU minutes (approx) | Notes |
| --- | --- | --- | --- |
| `launch` | both committed commands re-run on the frozen commit | ~4 | `results/launch-check.json` |
| `bench` x4 (off, spec) | high rate under two independent arrival seeds | ~16 | `results/bench60-4.5-*-seed{7,11}.json` |
| `bench` x2 (off, spec) | low rate under a second arrival seed | ~7 | `results/bench60-1.15-*-seed7.json` |
| `bench` x2 (off, spec) | 240 s window, 1097 requests, the scored request count | ~11 | `results/bench240-4.5-*.json` |

Session total: about **38 H100 minutes**, roughly **3 USD**. Arm total is
about **230 H100 minutes (3.8 h)** and **18 USD** of the 90 USD budget, so
spend was never the binding constraint; wall clock was.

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

### 2026-11-27 06:50 UTC — **Agent** — FlashInfer dropped for a Triton attention kernel

Hit `RuntimeError: Could not find nvcc` inside FlashInfer's JIT on the first
GPU run. Probed the pinned image: `cuda-toolkit==13.2.2` from the lock installs
`cuda-bindings`, `cuda-pathfinder` and the `nvidia/cu13` runtime libraries but
**no `nvcc`** anywhere on the filesystem, and FlashInfer's FA2 paged kernels are
compiled from C++ at first use.

Options considered: add a CUDA devel toolchain to the Modal image; ship
prebuilt JIT artifacts; use FlashInfer's cubin-distributed backends; write the
kernel. Chose to **write paged attention in Triton**:

* The submission has to launch in the host's container, where I cannot install
  a toolchain. A dependency that only compiles in my image is not a dependency
  I can ship.
* Triton compiles through its own backend, needs no CUDA toolkit, and is
  already how every other kernel in this engine is written.
* The performance exposure is small for this model. Attention is ~1% of prefill
  FLOPs at a 1k context and ~10% at 16k, because 52 layers of 6656-wide GEMMs
  dominate; and decode attention reads ~2 GiB against 55.8 GiB of weights per
  step. A kernel that is merely good, rather than world-class, costs little.

The kernel gives each program one block of query tokens for a single KV head
plus all 16 query heads sharing it, so KV is read once per block. Step planning
moved from pinned host tensors (FlashInfer's `plan` wanted them there) onto the
device.

### 2026-11-27 07:02 UTC — **Agent** — first correct output

`modal run infra/muse_modal.py --action smoke` replays
`/shared/fixtures/development-smoke.json` through the real SSE path with the
pinned grader's own client. All four checks pass: 16/16 token IDs equal,
text equal, `finish_reason` `length`, usage exact.

Timings on that run: weights 28.0s, kernel warmup 16.4s, TTFT 47.1 ms on an
82-token prompt (target 300 ms), TPOT 20.1 ms at batch 1 (target 50 ms).
A batch-1 decode step has to read all 55.8 GiB of weights, which is 16.7 ms at
H100 HBM bandwidth, so 20.1 ms is 83% of the hardware floor.

### 2026-11-27 07:20 UTC — **Agent** — scheduling fix found by benchmarking

First synthetic replay at the protocol's low rate (1.15 req/s, development
prompts in the scored category mix, gamma session gaps at the protocol CVs)
scored an HLS r-geomean of 0.597 with only 86% of requests inside their
targets. Time to first token for short function calls was 76 ms at p50 but
560 ms at p95 against a 300 ms target.

Cause: the per-step prefill budget was shared in `running` order, so a
16k-token prompt took nearly the whole budget and a freshly arrived 400-token
prompt got the 8 tokens left over — turning one prefill into fifty steps.

Fix: prefill candidates (both in-progress and waiting) are pooled and sorted
shortest-remaining-first, a sequence must be offered at least
`--min-prefill-chunk` tokens or it waits for the next step, and anything passed
over for `starve_steps` steps is promoted so long prompts still land.

Result at the same rate and seed: r-geomean 0.517, **100%** of requests inside
both targets, function-call p95 TTFT 560 ms to 172 ms. Evidence in
`results/bench-low-1.15.json`.

### 2026-11-27 07:40 UTC — **Agent** — CUDA graphs: small, kept anyway

Captured one decode graph per padded batch size (1..96, 14 buckets) to remove
~630 kernel launches per decode step. Measured gain was ~1%: r-geomean 0.517 to
0.514 at low rate, 0.759 to 0.740 at high rate.

The reason it is small is worth recording, because it also says where the
ceiling is. A decode step has to read all 51.88 GiB of weights, which takes
16.5 ms at H100 HBM3 bandwidth. Measured step time is 20.5 ms at batch 1 and
23.1 ms at batch 96 — 81% and 72% of HBM peak respectively. The step was
already bandwidth-bound, not launch-bound. Graphs are kept because they are
free once captured and they cut host CPU use, which matters when the event loop
is also serving 30 concurrent SSE streams.

### 2026-11-27 07:45 UTC — **Agent** — kernel efficiency measured

`--action profile` (`results/step-profile.json`), one H100:

| step | time | achieved |
| --- | --- | --- |
| decode, batch 1 | 20.5 ms | 2535 GiB/s weights = 81% of HBM peak |
| decode, batch 32 | 20.7 ms | 1548 tok/s |
| decode, batch 96 | 23.1 ms | 4154 tok/s, 72% of HBM peak |
| prefill, 512 tok | 41.3 ms | 12405 tok/s, 658 TFLOP/s |
| prefill, 1024 tok | 82.3 ms | 12446 tok/s, 660 TFLOP/s |
| prefill, 2048 tok | 159.5 ms | 12838 tok/s, 681 TFLOP/s |

681 TFLOP/s is 69% of the H100's 990 TFLOP/s dense BF16 peak, and decode is
within 20% of the memory-bandwidth floor. Both paths are close enough to the
hardware that further kernel work has little left to win; the remaining
headroom is in scheduling, which is where the next measurements went.

### 2026-11-27 07:42 UTC — **Agent** — correctness gate passes

`--action verify` captured 40 development requests across all four scored
categories through the real SSE path, then teacher-forced every served token
against the pinned HF BF16 reference — the same `HFReference` oracle the grader
uses, on the same checkpoint revision and GPU.

* overall mismatch rate **0.350%**, limit 0.5% (trusted vLLM and SGLang
  replays measured 0.30%-0.42%, so this sits inside the established band)
* worst request of 50+ tokens **1.95%**, limit 10%
* **zero** text failures: every streamed completion decoded exactly to
  `decode(prompt + visible) - decode(prompt)`
* zero replay errors; 26 of 40 requests were gate-eligible at 50+ tokens

Evidence in `results/reference-verification.json`.

### 2026-11-27 07:55 UTC — **Agent** — prefill budget swept at both rates

The per-step prefill token budget is the one knob that materially moves the
score, and it trades the 70% of requests with 300 ms targets against the 10%
with 1000 ms targets. Measured on the synthetic replay, same prompts and seed:

| `--prefill-tokens` | r-geo @ 4.5/s | inside targets | function r | long r | long TTFT p95 |
| --- | --- | --- | --- | --- | --- |
| 256 | 0.659 | 91.1% | 0.625 | 1.407 | 6132 ms |
| 384 | 0.662 | 93.0% | 0.647 | 1.125 | 3207 ms |
| **512** | **0.693** | 79.9% | 0.697 | 1.029 | 2868 ms |
| 1024 | 0.740 | 79.4% | 0.771 | 0.974 | 2071 ms |
| 2048 | 0.818 | 69.6% | 0.873 | 1.045 | 1888 ms |
| 3072 | 0.817 | 69.2% | 0.877 | 0.941 | 1625 ms |

At 1.15 req/s the ordering reverses mildly: 512 scores 0.522 and 1024 scores
0.514, because at low rate a 600-token prompt fits in one 1024-token step but
needs two 512-token steps, and there is no decode pressure to pay for it.

Chose **512** (`--prefill-tokens 512 --max-batch-tokens 640`). Geometric mean
across the two scored rates is 0.601 for 512 against 0.617 for 1024, so 512
wins overall, and it is the largest setting that keeps the long multi-turn
category at roughly its 1000 ms target rather than well past it. 256 and 384
score ~5% better at high rate but push long requests to 3-6x their target, and
this arm's development prompts top out around 6.4k tokens while the scored
long-multi-turn prompts may run to 16k — the smaller settings get worse as
prompts get longer, so they are the wrong side of that uncertainty.

### 2026-11-27 08:10 UTC — **Agent** — paths a short workload never reaches

`--action stress` covers three things the development replay cannot:

* **Prompt at the 16384-token limit**: served correctly, prompt echo exact,
  usage exact, TTFT 1.75 s. 16384 tokens is 1.28 s of GPU at the measured
  12838 tok/s prefill rate, so no scheduler can bring this under the 1000 ms
  target on one H100.
* **3000-token generation**: exactly 3000 tokens, coherent to the end,
  which exercises sliding-window page eviction many times over.
* **12 concurrent 8k-token prompts**: no errors, identical outputs, exact
  echoes.
* **KV exhaustion**: rerun with `--kv-gib 3.0`, which leaves 1008 full and 504
  sliding pages (0.09 GiB). This triggered the preempt-and-recompute path
  **4 times**; all 14 requests still finished with identical outputs and every
  page returned to its free list. That path had never run in any other test,
  and it is the one that would have silently broken a saturated scored replay.

Also hardened the engine loop: a failing step now fails only its own
sequences and logs, instead of propagating out of the scheduler task and
leaving every other in-flight request hanging. A sequence larger than the whole
cache is failed explicitly rather than retried forever.

### 2026-11-27 08:58 UTC — **Agent** — DFlash speculation implemented

The brief scores two launch configurations, and the earlier state of this arm
served the same engine for both. Speculation is now implemented for real.

**What DFlash is.** It is not a small autoregressive model. The pinned
assistant (`meta-models/Muse-Glimmer-30B-assistant`) is a 5-layer, 2.6 B
parameter block-diffusion drafter that proposes a whole block in one forward
pass. Its contract, read off the pinned `transformers`
`MuseGlimmerAssistantModel` and `DFlashTokenCandidateGenerator` (allowed as a
read-only test reference; none of it is imported in the serving path):

* It never sees prefix token ids. Its view of the prefix is the **target's own
  post-residual hidden states** at `target_layer_ids`, concatenated across
  those layers and projected by `encoder.fc` + `output_norm_enc`.
* `target_layer_ids = [1, 13, 25, 37, 49]` index **decoder layers**, not the
  usual `hidden_states` tuple. When `output_hidden_states` is a list,
  `transformers` does not prepend the embedding output
  (`utils/output_capturing.py`), so index `i` is the output of layer `i`.
  Reading these as tuple indices would have captured layers 0/12/24/36/48.
* The block is `[embed(anchor), embed(mask_token) * 15]` taken from the
  target's embedding table with the target's **embedding normalization
  bypassed** (`_get_noise_embeds`).
* Inside a layer, queries come from the block alone; keys and values come from
  `concat(encoded_context, block)`. The context keys and values are projected
  straight from the encoder output and **do not** pass through the layer's
  input norm. The block attends **bidirectionally** within a symmetric
  distance of 2048 (`abs(q_idx - kv_idx) <= sliding_window`), not causally.
* Slots 1..15 go through the **target's** `lm_head`; slot 0 is discarded.

**How it lands in this engine.** Verification needed almost no new machinery,
because a sequence with `k` pending tokens was already just a `k`-token causal
chunk. A drafted block is appended to the sequence's tokens and verified as a
16-token chunk that asks for a logit row per slot. Rollback is free: this
engine never truncates KV, it tracks `n_computed`, so rejected entries are
simply overwritten by the next step.

New pieces:

* `museengine/drafter.py`: the drafter forward, its context cache, and the
  encoder. One contiguous slab per sequence, so slab index is always
  `base_pos + i` and every query-key distance in the slab is the real token
  distance. The block's keys and values sit immediately after the context in
  the same slab, which is exactly the reference's "append then evict", and lets
  one paged-attention call cover context and block together with one page per
  sequence.
* `attention.py` grew a `CAUSAL` flag for the bidirectional diffusion window.
* `model.py` captures the five layers into a fixed `[token, layer, hidden]`
  buffer, so one sequence's confirmed tokens reshape straight into the matrix
  the encoder wants with no gather, and a CUDA-graphed decode step can fill it
  — which it must, because a sequence that decodes without speculating still
  has to keep the drafter's context in step.
* `scheduler.py` gained block selection, acceptance, context hand-off and an
  async drafting round. Drafting awaits its copy-back the same way the step's
  own tokens do, so a few milliseconds of drafter GPU time does not stall 30
  open SSE streams.

**Emitted tokens are always the target's.** Acceptance keeps the target's own
greedy token at every slot up to the first mismatch, plus the token after it
(which is correct because it came from a prefix the target itself produced).
The drafter's tokens are only ever a filter, so the served output is the greedy
output up to BF16 rounding, exactly as the protocol describes.

Context older than the drafter's 2048 window is dropped, and prompt tokens
that can never re-enter it are never ingested at all, so drafter prefill is
bounded at ~2048 tokens however long the prompt is.

### 2026-11-27 09:11 UTC — **Agent** — speculation measured at both scored rates

Earlier runs in this arm used a 45 s replay window and the new ones 60 s, which
is not a comparable pair: the window changes the arrival mix and the tail. All
four scored cells were therefore re-measured with the same build, window, seed
and prompt pool. `results/bench60-{rate}-{off,spec}.json`.

| | low 1.15 off | low 1.15 spec | high 4.5 off | high 4.5 spec |
| --- | --- | --- | --- | --- |
| r-geomean | 0.500 | **0.308** | 0.679 | **0.465** |
| inside both targets | 98.8% | 98.8% | 84.4% | **89.4%** |
| output tokens/s | 133.5 | 135.1 | 421.1 | **447.7** |
| chat TPOT p50 | 22.3 ms | **11.5 ms** | 28.6 ms | **15.2 ms** |
| function TPOT p50 | 22.1 ms | **5.5 ms** | 31.3 ms | **9.5 ms** |
| math TPOT p50 | 23.1 ms | **4.5 ms** | 29.7 ms | **6.8 ms** |
| long TPOT p50 | 23.6 ms | **7.6 ms** | 31.2 ms | **10.0 ms** |
| long TTFT p95 | 1015 ms | 1104 ms | 2507 ms | 4255 ms |

Acceptance is **77% per draft token** at the low rate and 76% at the high rate
(0.231 of 15 drafted tokens accepted on average is 3.2 accepted plus the
target's own token, so 4.2 tokens per verified block; a geometric fit gives
p = 0.77). A drafter that was subtly wrong would show up here as acceptance
near zero, because every emitted token is the target's either way.

**The one regression is time to first token for long multi-turn prompts**, and
it is inherent rather than a tuning mistake. A verified block costs 16 tokens
of compute and emits 4.2, so speculation is about 3.9x less compute-efficient
per token than plain decoding. At the high rate the GPU is what a 16k-token
prefill is waiting for, so that inefficiency comes straight out of prefill
throughput: long TTFT p50 goes 909 ms to 1297 ms and p95 2507 ms to 4255 ms.

Measured against the alternative of suppressing speculation whenever prompts
are queued — which at 4.5 req/s is nearly always — that would give back the
long category and lose the 2x improvement in every other category. The overall
per-request score is much better with speculation on (0.465 against 0.679) and
more requests land inside both their targets (89.4% against 84.4%), so
speculation stays on in configuration B and the trade is recorded here rather
than hidden.

`--num-speculative-tokens` stays at the pinned 15. Shortening the block would
raise compute efficiency per emitted token sharply (8 draft tokens would emit
3.8 at half the compute), but the protocol freezes the draft length for both
arms and both baselines, so it is not this agent's choice to make.

### 2026-11-27 09:12 UTC — **Agent** — speculation scheduling knobs

Two policies were added and measured rather than assumed:

* `--spec-reserve-prefill on` (default) sizes each drafting round from the step
  token budget that pending decodes and the prefill budget are not claiming,
  so a drafted block cannot shrink the prompt chunk sharing its step. It is
  close to a no-op on this workload, because the number of sequences ready for
  a block (4 to 5 per step) is well below what the budget allows; it bounds a
  regime the development workload does not reach. High rate r-geomean 0.422
  without (`results/bench-high-4.5-spec.json`), 0.406 with
  (`results/bench60-4.5-spec-reserve-norotation.json`).
* Blocks are handed out oldest-draft-first, so a capacity limit rotates
  through the running set instead of always favouring whoever was admitted
  earliest. Per-request scoring punishes starving a few sequences.

`--spec-slots 16` was never the binding constraint: peak concurrency was 8
sequences at the low rate and 19 to 28 at the high rate, with 5 slot misses in
the worst run, so the drafter's context cache stays at 0.79 GiB rather than
taking more from the KV pool.

Also fixed: `KVCache.describe()` under-reported cache size by the number of
layers sharing a page (a page is shared by every layer in its pool). Reporting
only; allocation was always sized correctly by `plan_pool_sizes`.

### 2026-11-27 09:14 UTC — **Agent** — how much of this is noise

The high-rate speculation cell was replayed twice with the identical build,
flags, window and arrival seed. `results/bench60-4.5-spec.json` and
`results/bench60-4.5-spec-repeat.json`:

| | run 1 | run 2 |
| --- | --- | --- |
| r-geomean | 0.465 | 0.419 |
| inside both targets | 89.4% | 91.8% |
| output tokens/s | 447.7 | 447.0 |
| long TTFT p95 | 4255 ms | 3500 ms |
| accepted fraction | 0.2207 | 0.2215 |

So run-to-run spread on this harness is about **±0.03 in r-geomean and ±10% on
the long category's tail**, while throughput and acceptance are stable to
under 1%. Three measurements of the high-rate speculation cell across the
session read 0.422, 0.406, 0.465 and 0.419.

Two consequences, and the second one corrects an earlier reading in this log:

* The speculation-on versus speculation-off difference (0.679 against
  0.43 ± 0.03 at the high rate, 0.500 against 0.308 at the low rate) is far
  outside that spread, so that conclusion holds.
* The two scheduling-policy comparisons above are **not** resolvable by the
  single runs they were based on. `--spec-reserve-prefill` measured 0.422
  without and 0.406 with, and oldest-draft-first measured 0.406 before
  (`results/bench60-4.5-spec-reserve-norotation.json`) and 0.465 after; both
  differences are inside the noise. Both stay on, but on
  their reasoning rather than on those numbers: one bounds a regime the
  development workload does not reach, the other stops a capacity limit from
  starving the same sequences every round. Neither is claimed as a measured
  win.

Resolving them properly needs repeats this arm's remaining budget does not
cover, so the honest record is that they are not distinguishable here.

### 2026-11-27 09:17 UTC — **Agent** — speculation under stress, and a bug it found

`--action stress --args "--spec"` ran the same four checks the engine-only
build passes, with the drafter active (`results/stress-spec.json`):

* **16384-token prompt**: exact echo, exact usage, TTFT 1.75 s. The drafter
  ingests only the last 2048 prompt positions, so a maximum-length prompt
  costs it nothing extra.
* **3000-token generation**: exactly 3000 tokens, coherent to the end, in
  8.8 s — 2.9 ms per token against 20 ms unspeculated, because this text is
  highly predictable: **69.5% of all drafted tokens accepted, 11.4 tokens per
  verified block**. It also compacts the drafter's context slab several times,
  which no shorter test reaches.
* **12 concurrent 8k-token prompts**: no errors, identical outputs, exact
  echoes.
* **Small cache** (`--kv-gib 3.0`, 1512 full and 756 sliding pages): all 14
  requests finished, every page returned to its free list, and admission
  control held residency at 10 sequences rather than over-committing.

The small-cache run **crashed on the first attempt**, before serving anything:

```
idx_s[off_s] = self._scratch_slide
IndexError: index 34 is out of bounds for axis 0 with size 34
```

The per-step `kv_indices` staging arrays were sized by the pool's page count.
That is right for real sequences, since each page belongs to one sequence, but
a CUDA-graph-captured batch also writes one scratch entry per padding row, and
with a pool smaller than `--max-seqs` the padding is what overflows. It is a
pre-existing bug, not a speculation bug; speculation only exposed it, because
its 6.3 GiB reserve shrank the explicit 3 GiB budget to nothing and collapsed
the sliding pool to 34 pages. Both are fixed: the arrays carry room for a full
batch of padding, and an explicit `--kv-gib` is no longer reduced again by the
headroom the fraction path reserves.

It is not reachable in either scored configuration — the pools there hold
11433 and 3264 pages against 96 seats — but it is exactly the failure that
turns a tight-memory replay into a server that never starts.

### 2026-11-27 09:19 UTC — **Agent** — the drafter checked against the reference assistant

The token gate cannot see a wrong drafter. Drafted tokens never reach the
output — acceptance keeps the target's own token either way — so a subtly wrong
drafter costs acceptance rate and nothing else, and every correctness check in
this arm would still pass. `--action draftcheck` closes that hole: it records
the drafter's actual proposals through the real serving path, then replays the
pinned `MuseGlimmerAssistantModel` on the same prefixes in a second job and
compares token for token. `results/draft-reference.json`, 24 blocks from 6
development prompts:

* **96.2% of drafted tokens identical** (333 of 346)
* **13 of 24 blocks identical in all 15 slots**
* mean first divergence at slot **11.7 of 15**
* every request's **first** block, the one straight off the prefill, is
  identical in all 15 slots — including `dev-long-0`, whose 5548-token prompt
  exercises the window truncation, where this engine keeps only the last 2048
  context positions and the reference keeps all 5548 and masks the rest

The residual 3.8% is late-slot BF16 disagreement on near-ties, which is what
the two arithmetics should differ by: this engine ingests context incrementally
through a windowed cache, the reference projects the whole prefix in one pass.
Divergences cluster at the end of blocks, never at the start, which is the
signature of accumulated rounding rather than a wrong contract.

This is what makes the layer choice, the bypassed embedding norm, the
bidirectional window, the encoder, the slab layout, RoPE and QK-norm all
verified rather than merely plausible.

### 2026-11-27 09:20 UTC — **Agent** — what is not covered

One path is reachable in the engine-only configuration but not, on this
hardware and these tests, with speculation on: **preempt-and-recompute while a
sequence holds a drafter slot**. Speculation makes requests finish so much
faster that admission control holds residency at 10 sequences and never
over-commits, so the smallest cache the pool planner will build
(`--kv-gib 2.0`, 1008 full and 504 sliding pages) still preempts zero times,
where the engine-only build preempted four times at the same page counts.
`results/stress-spec-kv2.json`.

The preemption code itself is the code that run exercised; what is new for
speculation is releasing the drafter slot, discarding unverified drafts, and
rebuilding the drafter's context during the replay prefill — and that last part
runs on every request. The safety net for the rest is explicit rather than
assumed: `_draft_candidates` checks that the drafter's context ends exactly
where the next block begins, and if it ever does not, the sequence decodes one
token the ordinary way and catches up, counted as `desync` in `/metrics`. That
counter was zero in every run, including all four stress configurations.

So the residual risk is a slower path, not a wrong one. Recorded rather than
claimed as tested.

### 2026-11-27 09:23 UTC — **Agent** — correctness gate passes with speculation on

The protocol applies the same teacher-forced BF16 token gate to speculative and
engine-only outputs, so the whole gate was rerun with the drafter active: 40
development requests across all four scored categories served through the real
SSE path, then every emitted token scored against the pinned HF BF16 reference
on the prefix the server actually produced.
`results/reference-verification-spec.json`:

| | speculation off | speculation on | limit |
| --- | --- | --- | --- |
| overall mismatch rate | 0.350% | **0.370%** | 0.5% |
| worst request (50+ tokens) | 1.95% | **1.56%** | 10% |
| text failures | 0 | **0** | 0 |
| eligible requests | 26 of 40 | 26 of 40 | |

Both sit inside the 0.30%-0.42% band the trusted vLLM and SGLang replays
measured. Per category with speculation on: chat 0.81%, long 0.24%, math 0.09%,
function 0.07%.

Two things worth recording about *where* the mismatches are, because the
pattern is what rules out a speculation-specific cause:

* They concentrate in **chat** (14 of 16), the category whose continuations are
  full of near-ties, and chat's rate is essentially unchanged by speculation
  (0.87% off, 0.81% on). Function and math, whose continuations are
  near-deterministic, stay at or below 0.09% in both.
* Verifying a block is a 16-token causal chunk, which is *closer* to the
  reference's own chunked teacher forcing than a one-token decode step is.
  That is the likely reason the worst request improves rather than degrades.

The gate was also rerun for the engine-only configuration on this final build,
because the speculation work restructured the step selection and commit path
that configuration A shares.

### 2026-11-27 09:30 UTC — **Agent** — why drafting is not throttled under load

The obvious response to the long-prompt TTFT cost is to stop drafting while
prompts are queued. Working the step arithmetic through says not to, and it is
worth writing down because it explains the whole shape of the result.

A step's time is the larger of reading the weights and doing the arithmetic.
From this arm's measured numbers (51.96 GiB at 2535 GiB/s, prefill at
12838 tok/s):

| step contents | tokens | weight floor | compute | step | bound by |
| --- | --- | --- | --- | --- | --- |
| 4.5 blocks, no prefill | 72 | 21.0 ms | 5.6 ms | 21.0 ms | weights |
| 16 blocks, no prefill | 256 | 21.0 ms | 19.9 ms | 21.0 ms | weights |
| 4.5 blocks + 512 prefill | 584 | 21.0 ms | 45.5 ms | 45.5 ms | compute |
| 16 blocks + 512 prefill | 768 | 21.0 ms | 59.8 ms | 59.8 ms | compute |

So verifying up to 16 blocks in a step that carries no prompt chunk is
**free** — the step has to read all 51.96 GiB either way, and 256 tokens of
arithmetic still fits under that floor. That is where the 3x to 5x improvement
in time per output token comes from, and it is why it costs nothing at the low
rate. Verification only costs time once a step is compute-bound, which is to
say once it is also carrying a prompt chunk.

Throttling drafting while prefill is pending would therefore give back the long
category's TTFT and surrender the benefit for however long prefill is active.
On the high-rate replay, prefill is 263234 tokens, which is 20.5 s of the 60 s
window, so roughly a third of the time: a third of decode steps would lose
speculation and go from about 10 ms to about 31 ms per token. Against that,
the long category is 16 of 282 requests. Trading a third of the TPOT win on
94% of requests for a 27% TTFT improvement on 6% of them is the wrong way
round, by about an order of magnitude in the per-request geomean.

Hence: draft freely, and accept the long-prompt TTFT cost. Recorded so the
choice is not mistaken for an oversight.

### 2026-11-27 16:06 UTC — **Agent** — the frozen build re-validated, and the grader's own checks

Third session. The brief's work was finished in the second session and the
three optimization rounds the budget allows were spent, so this session makes
no engine changes; it closes the gaps between "measured" and "measured on the
commit that will be graded", and finishes the protocol's reporting items.

Two things were worth re-running rather than assuming:

* **The committed launch commands, on the frozen commit.** The last code
  change in the previous session (566f3f6) removed a dead `Sequence` field
  *after* the last end-to-end run, so the submitted build had never been
  started. Re-ran `--action launch`, which spawns
  `python -m museengine.server` as a subprocess for each committed command and
  replays the development fixture through the pinned grader's client. Both
  configurations pass every check — token IDs, text, `finish_reason` and usage
  all exact — configuration B's counters show 14 of 14 drafted tokens accepted
  on the fixture, and `--prefix-cache on` is still refused with its message.
  Ready to serve in 44.1 s (A) and 23.0 s (B, warm page cache).
  `results/launch-check.json` now describes the frozen commit.
* **The grader policy stack itself.** `arena check-grader` is a host command
  and the `arena` CLI is not in the arm container, so the arm-side equivalent
  is `python /shared/bench/muse_score.py self-check`, which runs the pinned
  grader's own suite plus the experiment's request-length gate policy.
  All 16 checks pass: reference outputs in serial and under concurrency, wrong
  outputs, fabricated usage, truncated streams, a known score, the 50-token
  boundary, and the speculation cases including "a mismatched drafter hash is
  rejected". `results/grader-self-check.json`. This checks the grader, not
  this engine — but it means the numbers this arm reports and the ones the
  host computes come from a stack that behaves as documented.
### 2026-11-27 16:10 UTC — **Agent** — all four scored cells now have a repeat

The previous session measured run-to-run spread on one cell (high rate,
speculation on) and carried a single replay for the other three. The fourth
repeat finished after that session's last commit, so all four cells now have
two replays of the identical build, flags, window, prompt pool and arrival
seed. Means and ranges (r-geomean, lower is better):

| cell | run 1 | run 2 | mean | range |
| --- | --- | --- | --- | --- |
| low 1.15, speculation off | 0.500 | 0.516 | **0.508** | 0.016 |
| low 1.15, speculation on | 0.308 | 0.311 | **0.309** | 0.003 |
| high 4.5, speculation off | 0.679 | 0.660 | **0.669** | 0.019 |
| high 4.5, speculation on | 0.465 | 0.419 | **0.442** | 0.046 |

Throughput repeats to under 0.5% in every cell and acceptance to under 0.6%.
The spread is concentrated in the high-rate speculative cell, which is the one
whose tail depends on where a 16k-token prefill lands relative to the drafting
rounds.

So the headline numbers to read are the means: speculation is **1.64x** better
at the low rate (0.508 to 0.309) and **1.51x** at the high rate (0.669 to
0.442) on this harness's per-request HLS ratio, both far outside the spread.
`SUBMISSION.md` now reports means with the per-cell ranges instead of single
replays.

### 2026-11-27 16:12 UTC — **Agent** — the submission audited against the host's container

The launch commands run in the host's container, not in this arm's Modal
image, so anything the serving path imports has to exist in
`/shared/bench/common-stack.lock`. Checked every import reachable from
`python -m museengine.server`:

* `torch==2.15.0`, `triton==3.9.0`, `safetensors==0.8.0`, `numpy==2.3.4`,
  `tokenizers==0.23.1`, `transformers==5.19.0` and `aiohttp==3.14.5` are all
  pinned in the lock, so the serving path needs nothing the host does not have.
* `transformers` appears exactly once in the serving path, as
  `from transformers import AutoTokenizer` in `server.py`, which is the
  allowed tokenizer use. No transformers model class, layer, cache or
  `generate()` is imported anywhere in `museengine/`.
* `einops` and `accelerate` are in the Modal image only. `einops` is unused by
  the engine; `accelerate` is pulled in by the grader's `HFReference` oracle,
  which runs in its own image layer and never in the serving path. Neither is
  needed to launch the submission, and `accelerate` is deliberately not in the
  serving dependency set — it is not in the lock.
* Repo-wide scan for imports or installs of `vllm`, `sglang`, `sgl-kernel`,
  `sglang-kernel` or `tensorrt-llm`: none. The only mentions of vLLM and
  SGLang anywhere in the arm are prose in `AGENTS.md`, `DECISIONS.md` and
  `SUBMISSION.md`, where the protocol's baselines and mismatch band are
  discussed. The Modal image installs `flashinfer-python` (an allowed kernel
  library, kept because the image predates the decision to write the attention
  kernel in Triton) and `cuda-toolkit`, neither of which the engine imports.

### 2026-11-27 16:20 UTC — **Agent** — the same requests under independent arrival schedules

Everything measured in this arm so far came from one arrival schedule (seed
42). The protocol scores three high-rate groups: the first schedule replayed
faster, plus two more independently seeded ones with the same request IDs,
prompts and within-session turn order. A result tuned to one arrival pattern
would look fine here and move under scoring, so the bench harness now draws
the arrival schedule from `--seed` and the prompt pool from `--pool-seed`,
and the high rate was replayed under two further seeds with the pool held at
42.

High rate, 4.5 req/s (`results/bench60-4.5-{off,spec}-seed{7,11}.json`):

| | seed 42 (mean of 2) | seed 7 | seed 11 |
| --- | --- | --- | --- |
| requests in the window | 282 | 286 | 258 |
| r-geomean, speculation off | 0.669 | 0.645 | 0.642 |
| r-geomean, speculation on | **0.442** | **0.439** | **0.438** |
| inside both targets, off | 84.8% | 90.2% | 88.0% |
| inside both targets, on | 90.6% | 92.3% | 90.7% |
| long TTFT p95, off | 2448 ms | 1782 ms | 3425 ms |
| long TTFT p95, on | 3877 ms | 2181 ms | 4606 ms |

Low rate, 1.15 req/s (`results/bench60-1.15-{off,spec}-seed7.json`): 0.508 to
0.489 off and 0.310 to 0.301 on, with every request inside both targets under
the new schedule against 98.8% under seed 42.

What this says:

* **The speculative configuration is the stable one.** Its r-geomean across
  three independent high-rate schedules is 0.442, 0.439, 0.438 — a spread of
  0.005, smaller than the 0.046 run-to-run range of a single cell. Speculation
  off spreads 0.027 (0.669, 0.645, 0.642) and its mean is 0.652, so the
  speculation gain at the high rate is **1.48x** rather than the 1.51x read off
  seed 42 alone. At the low rate it is 1.63x.
* **The long category is where the arrival schedule shows up.** Its p95 TTFT
  moves by a factor of two across seeds in both configurations, and seed 11 is
  the unlucky one: fewer requests in the window (258) but more of them long
  and overlapping, which is exactly the arrangement that makes a 16k-token
  prefill queue behind another. No other category moves materially.
* Nothing in the earlier tuning was seed-specific. The prefill budget of 512
  and the drafting policies were chosen on seed 42; two schedules the engine
  had never seen reproduce the same ordering and the same conclusion.

### 2026-11-27 16:26 UTC — **Agent** — a 240 s window, because 60 s can flatter a saturated server

Every performance number in this arm came from a 60 s replay, and the scored
workload is built from 1000 held-out requests — at 4.5 req/s that is roughly
four minutes of arrivals, not one. The distinction matters because the
high-rate engine-only configuration runs the GPU **98% busy**: if the offered
rate were above the service rate, the backlog would grow for the whole window
and a 60 s measurement would report the latencies of a queue that had not
finished growing. So the harness now reports latency bucketed by arrival time,
and the high rate was replayed for 240 s — 1097 requests, the scored scale.

`results/bench240-4.5-off.json`, speculation off, by 30 s arrival bucket:

| bucket | 0-30 | 30-60 | 60-90 | 90-120 | 120-150 | 150-180 | 180-210 | 210-240 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| requests | 139 | 143 | 126 | 112 | 160 | 139 | 135 | 143 |
| r-geomean | 0.669 | 0.679 | 0.626 | 0.643 | 0.684 | 0.614 | 0.628 | 0.664 |
| TTFT p50 | 102 ms | 104 ms | 97 ms | 99 ms | 107 ms | 100 ms | 97 ms | 102 ms |
| TPOT p50 | 29.5 ms | 30.1 ms | 27.5 ms | 29.8 ms | 31.4 ms | 28.9 ms | 28.7 ms | 30.1 ms |

**No drift.** The last bucket is indistinguishable from the first, there is no
monotone trend in any column, and the whole replay drained in 247.5 s against a
240 s arrival window — seven seconds of tail, not a growing queue. Zero errors
and zero preemptions across 1097 requests, with the KV pool steady at
22.72 GiB and peak residency 29 sequences.

Two things follow:

* The 60 s numbers are **representative, and slightly pessimistic**: the
  240 s replay scores 0.652 against the 60 s mean of 0.669, and sustains
  461 output tokens/s against 422, because a short window pays proportionally
  more of the ramp-up.
* 98% GPU-busy is marginal stability rather than over-subscription on this
  mix. The engine's service rate is just above 4.5 req/s with speculation
  off, which is the regime the protocol intended by setting the high rate to
  about half of stock vLLM's measured capacity.

### 2026-11-27 16:30 UTC — **Agent** — the same window with speculation on, and what it changes

`results/bench240-4.5-spec.json`, same 1097 requests, same schedule:

| bucket | 0-30 | 30-60 | 60-90 | 90-120 | 120-150 | 150-180 | 180-210 | 210-240 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r-geomean | 0.524 | 0.498 | 0.456 | 0.446 | 0.552 | 0.470 | 0.437 | 0.463 |
| TTFT p50 | 158 ms | 147 ms | 129 ms | 127 ms | 145 ms | 134 ms | 132 ms | 133 ms |
| TPOT p50 | 10.1 ms | 10.5 ms | 9.2 ms | 8.9 ms | 12.7 ms | 10.0 ms | 9.9 ms | 9.7 ms |

Also flat, also zero errors and zero preemptions, draining in 248.5 s against
the 240 s window. Acceptance holds at 0.215 per draft token and 4.03 tokens
per verified block over 26856 blocks — the same as the 60 s runs, so
acceptance is a property of the text rather than of the window. 27 blocks of
26856 missed a drafter slot (0.1%), because peak residency was 22 against
`--spec-slots 16`; not worth raising the slot count for.

**This is the one place the long window changes a number rather than
confirming one.** At scored scale the speculation gain is **1.35x** (0.652 to
0.482), not the 1.48x the 60 s replays showed, and the reason is visible in
the table above:

* With speculation off the score is **time-per-output-token bound**: 30 ms
  against a 50 ms target is r = 0.60, while 100 ms of TTFT against 300 ms is
  only 0.33. The binding term is the one speculation fixes.
* With speculation on it is **time-to-first-token bound**: TPOT falls to
  ~10 ms (r = 0.20) and TTFT rises to ~133 ms (r = 0.44), so TTFT becomes the
  binding term for most requests. Drafting costs prefill throughput —
  16 tokens of compute per 4 emitted — and prefill is what TTFT waits on.

So configuration B's remaining headroom is entirely in prefill, not decode,
and a fourth optimization round would have gone there: speculation now pays
for itself twice over on TPOT and then runs into a different limit. The
budget allows three rounds and three were spent, so this is recorded as the
measured next step rather than taken.

GPU utilization is the other half of that story: 78.8% busy with speculation
on against 98.3% off, over the same requests in the same window. The
speculative configuration has headroom at the high rate; the engine-only one
does not.
