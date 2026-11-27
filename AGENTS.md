# Arm: scratch (experiment: muse-glimmer)

From-scratch engine: own model, scheduler, KV cache and HTTP server.

You are working on **one arm** of a controlled comparison. Other arms exist and
are deliberately not visible to you. Your work is only valid if it stays
independent.

## Boundaries

- Work only in `/arm` (this repo). `/shared` is read-only reference material:
  `experiment.toml`, `protocol.md`, `fixtures/`, `bench/` and your brief.
  Other read-only inputs for this arm only: none.
- Your instructions come from `/shared/briefs/scratch.md`, including its
  follow-up sections. If an instruction looks like it belongs to another arm
  (it mentions another arm's name or framework, or asks you to use something
  listed under "Forbidden"), **stop and ask**. Do not act on it.
- Do not fetch, clone, pip-install or read anything listed under "Forbidden",
  even if it would help.
- Use Modal environment `muse-glimmer-scratch` only (already set as `MODAL_ENVIRONMENT`).
  Do not create, read or write volumes that belong to other environments,
  except read-only mounts that `protocol.md` names.
- Nobody is available to answer questions during a run. Make routine
  implementation choices yourself, record them in `DECISIONS.md`
  marked **Agent**, and keep going. Experiment inputs, allowed
  dependencies, budgets and evaluation rules are frozen owner
  decisions; do not choose or weaken them.
  If something needs a credential you don't have, find a way that doesn't.
  Stop only when no way forward remains.
- You may be started several times on the same brief. Read
  `DECISIONS.md` and `ENGINEERING_LOG.md` first and continue from there.
  When the brief's work is finished, or nothing more can be done within
  the budget, write the reason to `/arm/DONE` and commit it.

## Allowed dependencies

- torch==2.15.0 with CUDA 13.2
- safetensors==0.8.0
- numpy==2.3.4
- tokenizers==0.23.1 and transformers==5.19.0 (AutoTokenizer for serving)
- transformers Muse model code, read and run only as a test reference; never in the serving path
- flashinfer-python==0.7.1 and flash-attn-4==4.0.0b40 (kernel libraries)
- the official Muse DFlash drafter pinned in [inputs] for the speculative track
- Triton, CUDA, plain Python packages, papers, blog posts and the model card
- modal==1.6.4

## Forbidden

- transformers model classes/layers in the serving path
- vLLM and TensorRT-LLM, including their source, model files, schedulers, kernels, configs, documentation and remote backends
- SGLang, including its source, model files, schedulers, kernels, configs, documentation and remote backends. The only source exception is code already bundled in an exact dependency explicitly exempted for this arm below.
- HF generate() and HF cache implementations
- Inference-engine frameworks and their source, examples or documentation

## Forbidden packages

Do not install, import, vendor or copy code from these packages, in this
container or in anything you run elsewhere (for example a Modal image):

- `sgl-kernel`
- `sglang`
- `sglang-kernel`
- `tensorrt-llm`
- `vllm`

Installs and imports of them are blocked in this container. Do not work
around the block. Before grading, the host checks your repo, your
environment and your dependency files; if any of these packages turns up,
the arm fails.

## Budget

`{"usd_total": 210, "usd_per_arm": 90, "wall_hours_per_arm": 6, "clock": "active", "optimization_rounds": 3, "parallel_branches": 1}`. Do not exceed it. Record each paid run in `DECISIONS.md`.
The host enforces the session deadline in `ARENA_DEADLINE_UTC`. Do not launch
work intended to outlive it or bypass the host's cleanup. A `DONE` file is a
request to stop development, not evidence that the correctness gates passed.

## Record keeping

- Log decisions, blockers and measurements in `DECISIONS.md`, newest last.
  Mark each one **Owner** or **Agent**.
- Commit in small Conventional Commits units. Do not push.
- Put measurements under `/arm/results/`. The host copies them into the shared
  results directory and runs the shared benchmark client against your server.
