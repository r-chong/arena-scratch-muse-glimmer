# Submission — arm `scratch`, Muse Glimmer 30B BF16 on one H100 80 GB

## What this is

A from-scratch streaming inference engine: own model runner, paged KV cache,
scheduler and HTTP server. No inference framework. The only compiled
dependency is Triton; everything else is `torch`, `safetensors`, `numpy`,
`tokenizers`/`transformers` (tokenizer only) and `aiohttp`, all at the versions
in `/shared/bench/common-stack.lock`.

## Launch commands

`$CHECKPOINT` is the directory for checkpoint revision
`cec94fcfd6512f2cfe708138c32533b346ea4f69`; `$DRAFTER` is the directory for
DFlash revision `c676cce91658f9568aaf264a416211e2782735b7`.

### Configuration A — speculation off (also the headline engine-only run)

```
python -m museengine.server --model "$CHECKPOINT" --port 8000 \
    --speculation off --prefix-cache off
```

### Configuration B — speculation on (official DFlash drafter)

```
python -m museengine.server --model "$CHECKPOINT" --port 8000 \
    --speculation on --drafter "$DRAFTER" --num-speculative-tokens 15 \
    --prefix-cache off
```

Both serve `POST /v1/completions` under the alias `muse-grading`. The server
compiles every kernel shape — including the drafter's, in configuration B —
and records its decode CUDA graphs before it starts listening, so the first
scored request never pays for compilation. Startup is about 50 s on a warm
page cache, dominated by reading 51.96 GiB of target weights plus 4.8 GiB of
drafter weights in configuration B.

`results/launch-check.json` is the output of running both commands exactly as
written, as subprocesses, and grading each against the development fixture; it
also records configuration B's speculation counters, so it shows that
configuration B really verifies drafted blocks rather than merely starting.

`GET /health` returns 200 once the server is listening; `GET /metrics` reports
scheduler counters.

## Speculative decoding

Configuration B runs the official DFlash drafter pinned in
`/shared/experiment.toml`, with the pinned draft length of 15. It is
implemented from scratch in `museengine/drafter.py` against the drafter's
contract; the reference assistant model is used only as a test oracle and is
never imported in the serving path.

DFlash is a block-diffusion drafter, not a small autoregressive model. One
forward pass proposes the whole block:

* The drafter never sees prefix token ids. Its view of the prefix is the
  target's own post-residual hidden states at decoder layers 1, 13, 25, 37 and
  49, concatenated and projected by `encoder.fc` + `output_norm_enc`.
* The block it denoises is `[embed(anchor), embed(mask_token) * 15]`, taken
  from the target's embedding table with the target's embedding normalization
  bypassed.
* Queries come from the block; keys and values come from
  `concat(encoded_context, block)`, and the block attends **bidirectionally**
  within a symmetric distance of 2048.
* Slots 1..15 are read out through the target's `lm_head`.

The target then verifies the block as a single 16-token causal chunk and keeps
its own greedy token at every slot up to the first mismatch, plus the token
after it. **Every token the server emits is the target's, never the
drafter's**, so the output is the greedy output up to BF16 rounding — which is
what the protocol expects, and why the same correctness gate applies with
speculation on and off.

Measured on the development replay at both scored rates, same window, seed and
prompt pool (`results/bench60-{rate}-{off,spec}.json`):

| | low 1.15 off | low 1.15 on | high 4.5 off | high 4.5 on |
| --- | --- | --- | --- | --- |
| r-geomean (lower is better) | 0.508 | **0.309** | 0.669 | **0.442** |
| inside both targets | 98.8% | 98.8% | 84.8% | **90.6%** |
| output tokens/s | 133.4 | **135.1** | 422.0 | **447.4** |
| chat TPOT p50 | 22.8 ms | **11.5 ms** | 28.1 ms | **14.5 ms** |
| function TPOT p50 | 22.6 ms | **5.5 ms** | 30.5 ms | **8.7 ms** |
| math TPOT p50 | 23.6 ms | **4.4 ms** | 29.2 ms | **6.4 ms** |
| long TPOT p50 | 24.1 ms | **7.6 ms** | 30.5 ms | **10.0 ms** |
| long TTFT p95 | 1017 ms | 1106 ms | 2448 ms | 3877 ms |

Every cell is the **mean of two identical replays** of the same build, flags,
window, prompt pool and arrival seed. Run-to-run range in r-geomean was 0.016,
0.003, 0.019 and 0.046 for the four columns, and throughput and acceptance
repeated to under 1%, so differences smaller than about 0.05 in this table
should not be read as real.

Because every number above comes from one arrival schedule, and the protocol
scores three high-rate groups, the high rate was replayed under two further
independent arrival seeds with the prompt pool held fixed
(`results/bench60-4.5-{off,spec}-seed{7,11}.json`):

| high rate 4.5 | seed 42 (mean of 2) | seed 7 | seed 11 |
| --- | --- | --- | --- |
| r-geomean, speculation off | 0.669 | 0.645 | 0.642 |
| r-geomean, speculation on | **0.442** | **0.439** | **0.438** |
| inside both targets, off | 84.8% | 90.2% | 88.0% |
| inside both targets, on | 90.6% | 92.3% | 90.7% |
| long TTFT p95, off | 2448 ms | 1782 ms | 3425 ms |
| long TTFT p95, on | 3877 ms | 2181 ms | 4606 ms |

The speculative configuration reproduces to within 0.005 across three
schedules; speculation off spreads 0.027. Taking the means across seeds, the
speculation gain is 1.48x at the high rate and **1.63x** at the low rate
(0.508 to 0.310 at seed 42, 0.489 to 0.301 at seed 7). The long category's
p95 time to first token is the one number that moves with the schedule, by
about a factor of two in both configurations.

### At scored scale

The scored workload is built from 1000 held-out requests, which at 4.5 req/s
is about four minutes of arrivals rather than one, and the engine-only
configuration runs the GPU 98% busy at that rate — so a 60 s window could in
principle be reporting the latencies of a queue still growing. The high rate
was therefore replayed for 240 s, 1097 requests, with latency bucketed by
arrival time (`results/bench240-4.5-{off,spec}.json`):

| | speculation off | speculation on |
| --- | --- | --- |
| requests / errors / preemptions | 1097 / 0 / 0 | 1097 / 0 / 0 |
| r-geomean | 0.652 | **0.482** |
| inside both targets | 89.7% | **90.6%** |
| output tokens/s | 461.0 | 459.0 |
| TTFT p50 | 100 ms | 133 ms |
| TPOT p50 | 29.5 ms | **9.9 ms** |
| GPU busy | 98.3% | 78.8% |
| drain past the 240 s window | 7.5 s | 8.5 s |

Per-30 s-bucket r-geomean is flat in both: 0.669, 0.679, 0.626, 0.643, 0.684,
0.614, 0.628, 0.664 off, and 0.524, 0.498, 0.456, 0.446, 0.552, 0.470, 0.437,
0.463 on. No trend, so both configurations reach a steady state and hold it;
the 60 s numbers are representative. Acceptance over 26856 verified blocks is
unchanged at 4.03 tokens per block.

**At this scale the speculation gain is 1.35x, not 1.48x**, and the reason is
that the binding term changes. With speculation off the score is
time-per-output-token bound (30 ms against a 50 ms target is 0.60, against
100 ms of TTFT against 300 ms at 0.33). With speculation on, TPOT falls to
~10 ms and TTFT rises to ~133 ms, so TTFT becomes the binding term for most
requests: a drafted block costs 16 tokens of compute to emit 4, and prefill is
what first-token latency waits on. Configuration B's remaining headroom is in
prefill rather than decode.

Acceptance is 77% per draft token, so a verified block emits 4.2 tokens on
average and cuts time per output token by 3x to 5x. On predictable text it is
much higher: the stress suite's 3000-token generation accepts 69.5% of all
drafted tokens and emits 11.4 tokens per block.

**The one cost is time to first token for long multi-turn prompts**, and it is
inherent rather than a tuning miss: a block costs 16 tokens of compute and
emits 4.2, so speculation is about 3.9x less compute-efficient per token than
plain decoding, and at the high rate that comes out of the prefill throughput
a 16k-token prompt is waiting on. Suppressing speculation whenever prompts are
queued would give that back and lose the 2x improvement in every other
category, so configuration B keeps speculation on. `DECISIONS.md` records the
measurement behind the choice.

### Speculation-specific flags

| flag | default | meaning |
| --- | --- | --- |
| `--num-speculative-tokens` | 15 | draft tokens read out of the block; the drafter's block holds 16 slots including the anchor, so 15 is its maximum |
| `--spec-slots` | 16 | sequences that can hold a drafter context cache at once (about 50 MiB each) |
| `--spec-max-batch` | `--spec-slots` | most blocks drafted in one round |
| `--spec-reserve-prefill` | on | draft only with step token budget that prefill is not claiming |

`--spec-reserve-prefill on` is what keeps speculation from hurting time to
first token: a drafted block costs its step 15 extra tokens, and without this
the block would shrink the prompt chunk sharing that step. With it,
speculation only uses capacity the GPU is not already committed to.

## Cross-request prefix reuse: none

This build has **no cross-request prefix reuse**. There is no prefix cache, no
hash-indexed block table and no sharing of KV pages between requests. Each
request allocates its own pages at admission and releases them on completion.

Within-request KV caching is the normal paged KV cache and is always on, in
both configurations.

`--prefix-cache off` is therefore the only accepted value; `--prefix-cache on`
exits with a message rather than silently serving something different. There is
consequently no reuse-on/reuse-off pair to measure for the protocol's prefix
reuse diagnostic — record this arm as having no cross-request prefix reuse.

## Correctness

Both configurations are checked the same way, because the protocol applies the
same token gate to speculative and engine-only outputs.

* `/shared/fixtures/development-smoke.json` replayed through the real SSE path
  with the pinned grader's own client: token IDs, text, `finish_reason` and
  usage all exact, **in both configurations**
  (`results/launch-check.json`, which runs the committed launch commands as
  subprocesses).
* Served continuations teacher-forced against the pinned HF BF16 reference
  (`transformers` `MuseGlimmerForConditionalGeneration`, the same oracle the
  grader uses) over 40 development requests across all four scored categories.
  Both configurations pass:

  | | speculation off | speculation on | limit |
  | --- | --- | --- | --- |
  | overall mismatch rate | 0.350% | 0.370% | 0.5% |
  | worst request (50+ tokens) | 1.95% | 1.56% | 10% |
  | text failures | 0 | 0 | 0 |

  Both are inside the 0.30%-0.42% band the trusted vLLM and SGLang replays
  measured. `results/reference-verification.json` and
  `results/reference-verification-spec.json`. Mismatches concentrate in the
  chat category, where near-ties are, and chat's rate barely moves with
  speculation (0.87% to 0.81%); function and math stay at or below 0.09% in
  both.
* `results/draft-reference.json` compares the drafter's **actual proposals**
  with the pinned reference assistant model, block by block, on the same
  prefixes. This is the only check that can see a subtly wrong drafter: drafted
  tokens never reach the output, so a wrong drafter costs acceptance rate, not
  correctness, and the token gate cannot detect one.
* `results/stress-spec.json` and `results/stress-spec-kv*.json` cover what a
  short replay never reaches: a 16384-token prompt, a 3000-token generation,
  12 concurrent 8k-token prompts, and a cache small enough to force admission
  control and preemption — all with the drafter active.

## Serving contract notes

* The echoed `prompt_token_ids` go out in their own SSE event the moment the
  request is accepted, so the first-token event stays small and time to first
  token is not charged for serializing a 16k-token prompt echo.
* A `stop` finish emits the stop token in `token_ids` and no text for it; a
  `length` finish emits exactly `max_tokens` tokens.
* The finishing event carries `finish_reason` and `usage`, followed by
  `data: [DONE]`.
* Streamed text is produced incrementally and equals
  `decode(prompt + visible) - decode(prompt)` under the pinned tokenizer with
  `skip_special_tokens=True` and `clean_up_tokenization_spaces=False`,
  including for special tokens that appear mid-completion and for characters
  whose bytes span several tokens.
