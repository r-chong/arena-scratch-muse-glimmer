"""The Muse Glimmer text decoder, rebuilt on paged attention.

Layer shape, norm placement, QK normalization, the sigmoid attention gate, the
NoPE full-attention layers and the final logit transform follow the pinned
reference exactly.  The execution strategy -- fused projections, Triton
elementwise kernels, a two-pool paged KV cache and ragged batches -- is this
engine's own.

The greedy sampler deliberately skips ``output_multiplier`` and the ``tanh``
logit softcap: both are strictly increasing scalar maps, so they cannot change
which vocabulary entry is the arg-max.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import kernels
from .attention import paged_attention
from .kvcache import KVCache, plan_pool_sizes
from .weights import load_model


@dataclass
class StepInput:
    """One scheduler step: a ragged batch of query tokens, all on the device."""

    n_tokens: int
    n_seqs: int
    n_blocks: int
    block_t: int
    token_ids: torch.Tensor       # int32 [n_tokens]
    positions: torch.Tensor       # int32 [n_tokens]
    slots_full: torch.Tensor      # int32 [n_tokens]
    slots_slide: torch.Tensor     # int32 [n_tokens]
    logits_rows: torch.Tensor     # int32 [n_rows]
    blk_seq: torch.Tensor         # int32 [n_blocks]
    blk_t0: torch.Tensor          # int32 [n_blocks]
    qo_indptr: torch.Tensor       # int32 [n_seqs + 1]
    page_base_full: torch.Tensor  # int32 [n_seqs + 1]
    kv_len_full: torch.Tensor     # int32 [n_seqs]
    kv_indices_full: torch.Tensor
    page_base_slide: torch.Tensor
    kv_len_slide: torch.Tensor
    kv_indices_slide: torch.Tensor
    decode_only: bool
    padded_to: int | None = None


class MuseModel:
    def __init__(self, checkpoint, device="cuda:0", *, page_size=64,
                 max_batch_tokens=640, max_seqs=96, kv_fraction=0.90,
                 kv_gib=None, block_n=128, prefill_block_t=4, max_logit_rows=None,
                 max_total_len=32768, reserve_gib=1.0, log=print):
        self.device = torch.device(device)
        torch.set_grad_enabled(False)
        torch.cuda.set_device(self.device)
        self.log = log

        self.cfg, self.weights, load_seconds = load_model(checkpoint, self.device)
        cfg = self.cfg
        self.log(f"weights loaded in {load_seconds:.1f}s "
                 f"({torch.cuda.memory_allocated(self.device) / 2 ** 30:.2f} GiB resident)")

        thetas = {t for t, kind in zip(cfg.layer_rope_theta, cfg.layer_types)
                  if kind == "sliding_attention"}
        if len(thetas) != 1:
            raise ValueError(f"expected a single RoPE theta on sliding layers, got {thetas}")
        self.rope_theta = thetas.pop()
        if any(t != 0.0 for t, kind in zip(cfg.layer_rope_theta, cfg.layer_types)
               if kind != "sliding_attention"):
            raise ValueError("expected the full-attention layers to be NoPE")

        self.page_size = page_size
        self.max_batch_tokens = max_batch_tokens
        self.max_seqs = max_seqs
        self.max_logit_rows = max_logit_rows or max_seqs
        self.sm_scale = float(cfg.head_dim) ** -0.5
        self.block_n = block_n
        self.prefill_block_t = prefill_block_t

        self._build_rope_tables(max_total_len)
        self._build_buffers()
        self.reserve_gib = reserve_gib
        self._build_cache(kv_fraction, kv_gib)

    # ----------------------------------------------------------------- setup #
    def _build_rope_tables(self, max_total_len):
        cfg = self.cfg
        limit = min(2 * cfg.max_position_embeddings, max(max_total_len, 4096) + 64)
        inv_freq = 1.0 / (self.rope_theta ** (
            torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=self.device)
            / cfg.head_dim))
        positions = torch.arange(limit, dtype=torch.float32, device=self.device)
        freqs = positions[:, None] * inv_freq[None, :]
        # The reference materializes cos/sin in bfloat16 before applying them;
        # matching that removes the dominant shared quantization error.
        self.cos = freqs.cos().to(torch.bfloat16).contiguous()
        self.sin = freqs.sin().to(torch.bfloat16).contiguous()
        self.max_position = limit

    def _build_buffers(self):
        cfg, t = self.cfg, self.max_batch_tokens
        kw = {"dtype": torch.bfloat16, "device": self.device}
        self.hidden = torch.empty((t, cfg.hidden_size), **kw)
        self.hidden_n = torch.empty((t, cfg.hidden_size), **kw)
        self.delta = torch.empty((t, cfg.hidden_size), **kw)
        self.qkvg = torch.empty((t, 2 * cfg.q_dim + 2 * cfg.kv_dim), **kw)
        self.q_buf = torch.empty((t, cfg.num_attention_heads, cfg.head_dim), **kw)
        self.k_buf = torch.empty((t, cfg.num_key_value_heads, cfg.head_dim), **kw)
        self.v_buf = torch.empty((t, cfg.num_key_value_heads, cfg.head_dim), **kw)
        self.attn = torch.empty((t, cfg.q_dim), **kw)
        self.gated = torch.empty((t, cfg.q_dim), **kw)
        self.gate_up = torch.empty((t, 2 * cfg.intermediate_size), **kw)
        self.mlp_out = torch.empty((t, cfg.intermediate_size), **kw)
        self.logits = torch.empty((self.max_logit_rows, cfg.vocab_size), **kw)
        self.rows_buf = torch.empty((self.max_logit_rows, cfg.hidden_size), **kw)
        self.graphs: dict[int, tuple] = {}
        self.graph_buckets: tuple[int, ...] = ()
        self.capture_layers: tuple[int, ...] = ()
        self.capture_buf = None
        self.gate_offset = cfg.q_dim + 2 * cfg.kv_dim
        # Transposed views so every projection is a TN GEMM with no copies.
        self.wt = [{"qkvg": layer.qkvg.t(), "o": layer.o.t(),
                    "gate_up": layer.gate_up.t(), "down": layer.down.t()}
                   for layer in self.weights.layers]
        self.lm_head_t = self.weights.lm_head.t()

    def set_capture_layers(self, layers):
        """Reserve a fixed buffer for hidden states the drafter consumes.

        The rows are laid out ``[token, layer, hidden]`` so that one sequence's
        confirmed tokens are a contiguous slice that reshapes straight into the
        ``[tokens, hidden * len(layers)]`` matrix the drafter's encoder wants --
        no gather, no transpose.  A fixed buffer also means a CUDA-graphed
        decode step can fill it, which it must, since a sequence that decodes
        without speculating still has to keep the drafter's context in step.
        """
        self.capture_layers = tuple(layers)
        if not layers:
            self.capture_buf = None
            return
        self.capture_buf = torch.empty(
            (self.max_batch_tokens, len(self.capture_layers), self.cfg.hidden_size),
            dtype=torch.bfloat16, device=self.device)
        self.capture_slot = {layer: i for i, layer in enumerate(self.capture_layers)}

    def captured_rows(self, first: int, count: int):
        """The captured states of ``count`` consecutive step rows."""
        return self.capture_buf[first:first + count].view(count, -1)

    def _build_cache(self, kv_fraction, kv_gib):
        cfg = self.cfg
        free, total = torch.cuda.mem_get_info(self.device)
        # Headroom the KV planner must not touch: cuBLAS workspaces, the
        # drafter's weights and context cache when speculation is on, and the
        # allocator slack a long-running server needs.
        reserve = int(self.reserve_gib * 2 ** 30)
        if kv_gib is not None:
            # An explicit budget has already decided how much to spend, so it
            # is not reduced again by the headroom the fraction path needs.
            budget, reserve = int(kv_gib * 2 ** 30), 0
        else:
            budget = int(free * kv_fraction)
        pages_full, pages_slide = plan_pool_sizes(
            budget, self.page_size, len(cfg.full_layers), len(cfg.sliding_layers),
            cfg.num_key_value_heads, cfg.head_dim, cfg.sliding_window,
            self.max_seqs, reserve)
        self.cache = KVCache(cfg, self.device, self.page_size, pages_full, pages_slide)
        self.log(f"GPU free {free / 2 ** 30:.2f} of {total / 2 ** 30:.2f} GiB; "
                 f"kv cache {self.cache.describe()}")

    # --------------------------------------------------------------- forward #
    def hidden_states(self, step: StepInput, capture: tuple[int, ...] = ()):
        """Run the decoder stack; return the normalized final hidden states.

        ``capture`` names decoder layers whose post-residual output should be
        copied out (the DFlash drafter consumes a few of them).
        """
        cfg = self.cfg
        n = step.n_tokens
        hidden, hidden_n, delta = self.hidden[:n], self.hidden_n[:n], self.delta[:n]
        qkvg = self.qkvg[:n]
        q_buf, k_buf, v_buf = self.q_buf[:n], self.k_buf[:n], self.v_buf[:n]
        attn, gated = self.attn[:n], self.gated[:n]
        gate_up, mlp_out = self.gate_up[:n], self.mlp_out[:n]
        attn3 = attn.view(n, cfg.num_attention_heads, cfg.head_dim)
        captured: dict[int, torch.Tensor] = {}

        kernels.embed(step.token_ids, self.weights.embed, cfg.rms_norm_eps,
                      normalize=True, out=hidden)
        kernels.rmsnorm(hidden, self.weights.layers[0].input_norm, cfg.rms_norm_eps,
                        centered=True, out=hidden_n)

        last_index = cfg.num_hidden_layers - 1
        for index, layer in enumerate(self.weights.layers):
            wt = self.wt[index]
            sliding = cfg.layer_types[index] == "sliding_attention"

            torch.mm(hidden_n, wt["qkvg"], out=qkvg)
            kernels.qk_norm_rope(
                qkvg, step.positions, self.cos, self.sin, q_buf, k_buf, v_buf,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                cfg.rms_norm_eps, cfg.qk_scale_factor, apply_rope=sliding)

            k_pool, v_pool = self.cache.pool_for(index)
            kernels.kv_write(k_buf, v_buf, k_pool, v_pool,
                             step.slots_slide if sliding else step.slots_full)
            paged_attention(
                q_buf, attn3, k_pool, v_pool,
                step.kv_indices_slide if sliding else step.kv_indices_full,
                step.blk_seq, step.blk_t0, step.qo_indptr,
                step.kv_len_slide if sliding else step.kv_len_full,
                step.page_base_slide if sliding else step.page_base_full,
                sm_scale=self.sm_scale,
                window=cfg.sliding_window if sliding else 0,
                n_kv_heads=cfg.num_key_value_heads, group=cfg.num_key_value_groups,
                head_dim=cfg.head_dim, page_size=self.page_size,
                block_t=step.block_t, block_n=self.block_n,
                num_warps=4 if step.block_t == 1 else 8)

            kernels.gate_mul(attn, qkvg, self.gate_offset, out=gated)
            torch.mm(gated, wt["o"], out=delta)
            kernels.norm_add_norm(delta, hidden, layer.post_attn_norm, cfg.post_norm_eps,
                                  layer.pre_ff_norm, cfg.rms_norm_eps,
                                  centered_b=True, out=hidden_n)

            torch.mm(hidden_n, wt["gate_up"], out=gate_up)
            kernels.swiglu(gate_up, out=mlp_out)
            torch.mm(mlp_out, wt["down"], out=delta)
            if index == last_index:
                next_weight, next_eps, centered = self.weights.final_norm, cfg.rms_norm_eps, False
            else:
                nxt = self.weights.layers[index + 1]
                next_weight, next_eps, centered = nxt.input_norm, cfg.rms_norm_eps, True
            kernels.norm_add_norm(delta, hidden, layer.post_ff_norm, cfg.post_norm_eps,
                                  next_weight, next_eps, centered_b=centered, out=hidden_n)
            if index in capture:
                self.capture_buf[:n, self.capture_slot[index]].copy_(hidden)
                captured[index] = self.capture_buf[:n, self.capture_slot[index]]
        return hidden_n, captured

    def forward(self, step: StepInput, capture: tuple[int, ...] = ()):
        """Return ``(greedy_token_ids, captured_hidden_states)`` for this step."""
        hidden_n, captured = self.hidden_states(step, capture)
        rows = step.logits_rows.numel()
        picked = self.rows_buf[:rows]
        torch.index_select(hidden_n, 0, step.logits_rows, out=picked)
        logits = self.logits[:rows]
        torch.mm(picked, self.lm_head_t, out=logits)
        return logits.argmax(dim=-1, keepdim=False), captured

    # ---------------------------------------------------------- CUDA graphs #
    def capture_decode_graphs(self, make_step, buckets, log=None, capture=()):
        """Record one graph per padded decode batch size.

        A batch-1 decode step issues ~630 kernels to read 55.8 GiB of weights;
        the launches alone cost about a sixth of the step.  Replaying a graph
        removes them.  Capture needs every step tensor at a fixed address, which
        the scheduler's single pinned staging block already guarantees, and
        every kernel already compiled, which warmup guarantees.
        """
        log = log or self.log
        recorded = []
        side = torch.cuda.Stream(device=self.device)
        for size in sorted(set(buckets)):
            if size > self.max_logit_rows or size > self.max_batch_tokens:
                continue
            step = make_step(size)
            # Warm up on a side stream, as CUDA graph capture requires: it
            # settles cuBLAS workspaces and any lazy kernel setup off the
            # capture stream.
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.forward(step, capture)
            torch.cuda.current_stream(self.device).wait_stream(side)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                sampled, _ = self.forward(step, capture)
            self.graphs[size] = (graph, sampled)
            recorded.append(size)
        self.graph_buckets = tuple(recorded)
        torch.cuda.synchronize(self.device)
        log(f"captured decode graphs for batches {recorded}")

    def bucket_for(self, batch: int) -> int | None:
        for size in self.graph_buckets:
            if size >= batch:
                return size
        return None

    def replay(self, bucket: int) -> torch.Tensor:
        graph, sampled = self.graphs[bucket]
        graph.replay()
        return sampled

    def logits_for(self, step: StepInput, capture: tuple[int, ...] = ()):
        hidden_n, captured = self.hidden_states(step, capture)
        rows = step.logits_rows.numel()
        picked = self.rows_buf[:rows]
        torch.index_select(hidden_n, 0, step.logits_rows, out=picked)
        logits = self.logits[:rows]
        torch.mm(picked, self.lm_head_t, out=logits)
        return logits, captured
