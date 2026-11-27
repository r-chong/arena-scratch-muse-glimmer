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
from .kvcache import KVCache, plan_pool_sizes
from .weights import load_model


@dataclass
class StepInput:
    """One scheduler step: a ragged batch of query tokens.

    Planning tensors stay on the host because FlashInfer's ``plan`` reads them
    there; feeding it device tensors would make every step wait on the GPU.
    """

    n_tokens: int
    n_seqs: int
    token_ids: torch.Tensor       # int32 [n_tokens], device
    positions: torch.Tensor       # int32 [n_tokens], device
    slots_full: torch.Tensor      # int32 [n_tokens], device
    slots_slide: torch.Tensor     # int32 [n_tokens], device
    logits_rows: torch.Tensor     # int32 [n_rows], device
    qo_indptr: torch.Tensor       # int32 [n_seqs + 1], host
    kv_indptr_full: torch.Tensor
    kv_indices_full: torch.Tensor
    kv_last_full: torch.Tensor
    kv_indptr_slide: torch.Tensor
    kv_indices_slide: torch.Tensor
    kv_last_slide: torch.Tensor
    decode_only: bool


class MuseModel:
    def __init__(self, checkpoint, device="cuda:0", *, page_size=64,
                 max_batch_tokens=2048, max_seqs=128, kv_fraction=0.90,
                 kv_gib=None, workspace_mb=192, max_logit_rows=None,
                 max_total_len=32768, log=print):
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
        self.window_left = cfg.sliding_window - 1

        self._build_rope_tables(max_total_len)
        self._build_buffers()
        self._build_cache(kv_fraction, kv_gib, workspace_mb)
        self._build_wrappers(workspace_mb)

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
        self.gate_offset = cfg.q_dim + 2 * cfg.kv_dim
        # Transposed views so every projection is a TN GEMM with no copies.
        self.wt = [{"qkvg": layer.qkvg.t(), "o": layer.o.t(),
                    "gate_up": layer.gate_up.t(), "down": layer.down.t()}
                   for layer in self.weights.layers]
        self.lm_head_t = self.weights.lm_head.t()

    def _build_cache(self, kv_fraction, kv_gib, workspace_mb):
        cfg = self.cfg
        free, total = torch.cuda.mem_get_info(self.device)
        reserve = int(3 * workspace_mb * 2 ** 20) + (1 << 30)
        budget = int(kv_gib * 2 ** 30) if kv_gib is not None else int(free * kv_fraction)
        pages_full, pages_slide = plan_pool_sizes(
            budget, self.page_size, len(cfg.full_layers), len(cfg.sliding_layers),
            cfg.num_key_value_heads, cfg.head_dim, cfg.sliding_window,
            self.max_seqs, reserve)
        self.cache = KVCache(cfg, self.device, self.page_size, pages_full, pages_slide)
        self.log(f"GPU free {free / 2 ** 30:.2f} of {total / 2 ** 30:.2f} GiB; "
                 f"kv cache {self.cache.describe()}")

    def _build_wrappers(self, workspace_mb):
        import flashinfer

        def workspace(megabytes):
            return torch.empty(megabytes * 2 ** 20, dtype=torch.uint8, device=self.device)

        self.prefill_full = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(workspace_mb), "NHD")
        self.prefill_slide = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(workspace_mb), "NHD")
        self.decode_full = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(workspace_mb // 2), "NHD", use_tensor_cores=True)
        self.decode_slide = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(workspace_mb // 2), "NHD", use_tensor_cores=True)

    # --------------------------------------------------------------- forward #
    def _plan(self, step: StepInput):
        cfg = self.cfg
        shared = dict(num_qo_heads=cfg.num_attention_heads,
                      num_kv_heads=cfg.num_key_value_heads,
                      page_size=self.page_size, q_data_type=torch.bfloat16,
                      kv_data_type=torch.bfloat16, sm_scale=self.sm_scale)
        if step.decode_only:
            self.decode_full.plan(step.kv_indptr_full, step.kv_indices_full, step.kv_last_full,
                                  head_dim=cfg.head_dim, window_left=-1, **shared)
            self.decode_slide.plan(step.kv_indptr_slide, step.kv_indices_slide,
                                   step.kv_last_slide, head_dim=cfg.head_dim,
                                   window_left=self.window_left, **shared)
        else:
            self.prefill_full.plan(step.qo_indptr, step.kv_indptr_full, step.kv_indices_full,
                                   step.kv_last_full, head_dim_qk=cfg.head_dim, causal=True,
                                   window_left=-1, **shared)
            self.prefill_slide.plan(step.qo_indptr, step.kv_indptr_slide, step.kv_indices_slide,
                                    step.kv_last_slide, head_dim_qk=cfg.head_dim, causal=True,
                                    window_left=self.window_left, **shared)

    def hidden_states(self, step: StepInput, capture: tuple[int, ...] = ()):
        """Run the decoder stack; return the normalized final hidden states.

        ``capture`` names decoder layers whose post-residual output should be
        copied out (the DFlash drafter consumes a few of them).
        """
        cfg = self.cfg
        n = step.n_tokens
        self._plan(step)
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
            if step.decode_only:
                runner = self.decode_slide if sliding else self.decode_full
            else:
                runner = self.prefill_slide if sliding else self.prefill_full
            runner.run(q_buf, (k_pool, v_pool), out=attn3)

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
                captured[index] = hidden.clone()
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

    def logits_for(self, step: StepInput, capture: tuple[int, ...] = ()):
        hidden_n, captured = self.hidden_states(step, capture)
        rows = step.logits_rows.numel()
        picked = self.rows_buf[:rows]
        torch.index_select(hidden_n, 0, step.logits_rows, out=picked)
        logits = self.logits[:rows]
        torch.mm(picked, self.lm_head_t, out=logits)
        return logits, captured
