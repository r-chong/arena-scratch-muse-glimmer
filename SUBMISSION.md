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

### Configuration B — speculation on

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

## Speculative decoding: not implemented

**Configuration B serves the identical engine to configuration A.** No
speculative decoding of any kind is implemented in this build. The flag is
accepted, `--drafter` is validated as an existing directory, and the server
prints three `WARNING` lines at startup saying so.

Why it is still a runnable command rather than an error: a server that refuses
to start would leave both speculation-on conditions with no trace and no score
at all, whereas this serves a correct, measured engine. Expect configuration B
to score like configuration A, and expect the grader's speculation parity
diagnostic to report zero differing requests between the on and off traces,
because the two runs are the same code on the same inputs.

The reasoning behind not building it, and what it would have taken, is in
`DECISIONS.md`.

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
