# Measurements

Every file here is the output of a driver in `scripts/`, run on one H100 80 GB
in Modal environment `muse-glimmer-scratch`. `-spec` means the pinned DFlash
drafter was active with 15 speculative tokens; no suffix means engine-only.

## Scored configurations

| File | What it is |
| --- | --- |
| `launch-check.json` | the two committed launch commands run as subprocesses and graded against the development fixture, plus configuration B's speculation counters |
| `reference-verification.json` | teacher-forced BF16 token gate, speculation off |
| `reference-verification-spec.json` | the same gate, speculation on |
| `bench60-{1.15,4.5}-{off,spec}.json` | the four scored cells: low and high rate, speculation off and on, 60 s window, arrival seed 42 |
| `bench60-*-repeat.json` | a second replay of the same cell, for run-to-run spread |
| `bench60-4.5-{off,spec}-seed{7,11}.json` | the high rate under two further independent arrival seeds, prompt pool held at seed 42 |
| `bench60-1.15-{off,spec}-seed7.json` | the low rate under a second arrival seed |
| `bench240-4.5-{off,spec}.json` | the high rate for 240 s, 1097 requests, with latency bucketed by arrival time |
| `grader-self-check.json` | the pinned grader's own suite plus this experiment's request-length gate policy, run locally |

The four scored cells and their repeats are the numbers to read, as means of
the two replays, with `bench240-*` as the check that they hold at the scored
request count. Differences below about 0.05 in `hls_r_geomean` are inside
the measured spread; the per-cell ranges are in `SUBMISSION.md`.

## Supporting evidence

| File | What it is |
| --- | --- |
| `draft-reference.json` | the drafter's actual proposals against the pinned reference assistant model, block by block |
| `stress-spec.json` | 16384-token prompt, 3000-token generation, 12 concurrent 8k prompts, with the drafter active |
| `stress-spec-kv{2,3}.json` | the same, with the KV budget cut to 2 and 3 GiB |
| `step-profile.json` | isolated decode and prefill step times against the hardware's bandwidth and FLOP ceilings |
| `smoke-development.json` | the development fixture through the real SSE path |
| `reference-verification*-capture.json` | the served continuations the gate scored |

## Superseded

`bench-{low,high}-*.json` used a 45 s window and are kept only because
`DECISIONS.md` cites them; `bench60-*-reserve-norotation.json` are
intermediate policy variants cited in the same place. Neither set is a
scored-configuration measurement.
