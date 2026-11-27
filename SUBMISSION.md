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
compiles every kernel shape and records its decode CUDA graphs before it starts
listening, so the first scored request never pays for compilation. Startup is
about 30 s on a warm page cache, dominated by reading 51.96 GiB of weights.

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

Measured on the development replay: **76% per-token acceptance**, 4.1 to 4.2
tokens emitted per verified block, which cuts time per output token by 3x to
5x depending on category (see `results/bench-*-spec.json`).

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

* `/shared/fixtures/development-smoke.json` replayed through the real SSE path
  with the pinned grader's own client: 16/16 token IDs equal to the fixture,
  text equal, `finish_reason` `length`, usage exact.
* Served continuations teacher-forced against the pinned HF BF16 reference
  (`transformers` `MuseGlimmerForConditionalGeneration`, the same oracle the
  grader uses) on development prompts across all four scored categories. See
  `results/` for the measured overall and worst-request mismatch rates against
  the 0.5% and 10% limits.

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
