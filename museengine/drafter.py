"""The official Muse DFlash drafter, rebuilt on this engine's own primitives.

DFlash is a block-diffusion drafter, not a small autoregressive model.  One
forward pass proposes a whole block of ``block_size`` tokens:

* The drafter never sees token ids except for one "anchor" -- the token the
  target just produced.  Its view of the prefix is the target's own hidden
  states, taken post-residual from decoder layers ``target_layer_ids``,
  concatenated across those layers and projected down by ``encoder.fc``.
* The block it denoises is ``[embed(anchor), embed(mask) * (block_size - 1)]``,
  using the target's embedding table **without** the target's embedding
  normalization.
* Inside a layer the queries come from the block alone, while the keys and
  values come from ``concat(encoded_context, block)``.  The context keys and
  values are projected straight from the encoder output -- they do not pass
  through the layer's input norm -- and they are the same for every round, so
  they are cached.  The block's own keys and values are transient: the next
  round overwrites them.
* The block attends **bidirectionally** within a symmetric distance of
  ``sliding_window``, so slot ``j`` sees both the context and the rest of the
  block.
* Slots ``1..block_size-1`` are read out through the target's ``lm_head``; slot
  0 (the anchor) is discarded.

Everything above is this engine's own code: the contract is the reference's,
the implementation is not.  The reference assistant model is only ever used as
a test oracle.

Cache layout
------------
A sequence's context keys and values live in one contiguous slab per slot, so
slab index ``i`` is always token position ``base_pos + i``.  That keeps every
query-key distance in the slab equal to the real token distance, which is what
lets the paged attention kernel apply the sliding window directly, and it lets
the block's keys and values sit immediately after the context in the same slab
(one "page" per sequence).  Context older than the window is dropped by
compacting the slab, which is sound for exactly the reason it is sound in the
target's sliding pool: the mask depends only on the distance.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from . import kernels
from .attention import paged_attention, plan_blocks
from .weights import load_drafter


class DrafterSlots:
    """LIFO free list over drafter cache slots."""

    def __init__(self, total: int):
        self.total = total
        self._free = list(range(total - 1, -1, -1))

    @property
    def n_free(self) -> int:
        return len(self._free)

    def alloc(self) -> int | None:
        return self._free.pop() if self._free else None

    def release(self, slot: int):
        self._free.append(slot)


def estimate_bytes(cfg, slots: int, max_batch: int, vocab: int,
                   slack: int = 512) -> int:
    """Device memory a drafter will hold, so the KV planner can leave room."""
    hidden, inter = cfg.hidden_size, cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    per_layer = (hidden * (q_dim + 2 * kv_dim) + q_dim * hidden
                 + 3 * hidden * inter + 2 * hidden + 2 * cfg.head_dim)
    weights = 2 * (cfg.num_hidden_layers * per_layer
                   + hidden * len(cfg.target_layer_ids) * hidden + 2 * hidden)
    slab = cfg.sliding_window + slack + cfg.block_size
    cache = 2 * 2 * cfg.num_hidden_layers * slots * slab * kv_dim
    rows = max_batch * cfg.block_size
    activations = 2 * rows * (4 * hidden + q_dim + 2 * kv_dim + q_dim
                              + 3 * inter + hidden)
    logits = 2 * max_batch * (cfg.block_size - 1) * (vocab + hidden)
    return weights + cache + activations + logits


class Drafter:
    def __init__(self, path, model, *, slots=16, slack=512, max_batch=32,
                 block_n=128, log=print):
        self.model = model
        self.device = model.device
        self.log = log
        self.cfg, self.weights, load_seconds = load_drafter(path, self.device)
        cfg = self.cfg
        self.block = cfg.block_size
        self.n_spec = self.block - 1
        self.window = cfg.sliding_window
        self.max_ctx = self.window
        self.slab = self.max_ctx + slack + self.block
        self.max_batch = max_batch
        self.block_n = block_n
        self.n_layers = cfg.num_hidden_layers
        self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.dim = cfg.head_dim
        self.group = self.heads // self.kv_heads
        self.sm_scale = float(self.dim) ** -0.5
        self.target_layers = tuple(cfg.target_layer_ids)

        if cfg.hidden_size != model.cfg.hidden_size:
            raise ValueError("drafter and target hidden sizes differ")
        if any(t != "sliding_attention" for t in cfg.layer_types):
            raise ValueError(f"unexpected drafter layer types {cfg.layer_types}")
        if max(self.target_layers) >= model.cfg.num_hidden_layers:
            raise ValueError(f"target_layer_ids {self.target_layers} exceed the target stack")
        if cfg.rope_theta != model.rope_theta:
            raise ValueError(f"drafter RoPE theta {cfg.rope_theta} differs from the "
                             f"target's sliding theta {model.rope_theta}")

        kw = {"dtype": torch.bfloat16, "device": self.device}
        shape = (self.n_layers, slots, self.slab, self.kv_heads, self.dim)
        self.k_ctx = torch.empty(shape, **kw)
        self.v_ctx = torch.empty(shape, **kw)
        self.slots = DrafterSlots(slots)
        self.ctx_len = np.zeros(slots, dtype=np.int64)
        self.base_pos = np.zeros(slots, dtype=np.int64)
        # Flat [slots * slab, heads, dim] views for the scatter kernel.
        self._k_flat = [self.k_ctx[i].view(-1, self.kv_heads, self.dim)
                        for i in range(self.n_layers)]
        self._v_flat = [self.v_ctx[i].view(-1, self.kv_heads, self.dim)
                        for i in range(self.n_layers)]

        self.wt = [{"q": layer.qkv[:self.heads * self.dim].t(),
                    "k": layer.qkv[self.heads * self.dim:
                                   (self.heads + self.kv_heads) * self.dim].t(),
                    "v": layer.qkv[(self.heads + self.kv_heads) * self.dim:].t(),
                    "o": layer.o.t(), "gate_up": layer.gate_up.t(),
                    "down": layer.down.t()}
                   for layer in self.weights.layers]
        self.enc_t = self.weights.encoder_fc.t()
        self.mask_token = cfg.mask_token_id

        rows = max_batch * self.block
        self.h = torch.empty((rows, cfg.hidden_size), **kw)
        self.hn = torch.empty((rows, cfg.hidden_size), **kw)
        self.delta = torch.empty((rows, cfg.hidden_size), **kw)
        self.q_buf = torch.empty((rows, self.heads, self.dim), **kw)
        self.k_buf = torch.empty((rows, self.kv_heads, self.dim), **kw)
        self.v_buf = torch.empty((rows, self.kv_heads, self.dim), **kw)
        self.attn = torch.empty((rows, self.heads * self.dim), **kw)
        self.gate_up = torch.empty((rows, 2 * cfg.intermediate_size), **kw)
        self.mlp_out = torch.empty((rows, cfg.intermediate_size), **kw)
        self._noise_ids = torch.full((rows,), self.mask_token,
                                     dtype=torch.int32, device=self.device)
        self._positions = torch.empty((rows,), dtype=torch.int64, device=self.device)
        # Rows 1..block-1 of every block: slot 0 is the anchor and is discarded.
        spec_rows = (np.arange(max_batch)[:, None] * self.block
                     + np.arange(1, self.block)[None, :]).reshape(-1)
        self._spec_rows = torch.as_tensor(spec_rows, device=self.device)
        self.logits = torch.empty((max_batch * self.n_spec, model.cfg.vocab_size), **kw)
        self.rows_buf = torch.empty((max_batch * self.n_spec, cfg.hidden_size), **kw)
        self._slot_pages = torch.empty((max_batch,), dtype=torch.int32, device=self.device)
        self._page_base = torch.arange(max_batch + 1, dtype=torch.int32,
                                       device=self.device)
        self._kv_len = torch.empty((max_batch,), dtype=torch.int32, device=self.device)
        self._qo = torch.arange(0, (max_batch + 1) * self.block, self.block,
                                dtype=torch.int32, device=self.device)
        blk_seq, blk_t0 = plan_blocks(np.full(max_batch, self.block, dtype=np.int64),
                                      self.block)
        self._blk_seq = torch.as_tensor(blk_seq, device=self.device)
        self._blk_t0 = torch.as_tensor(blk_t0, device=self.device)
        self._host_i32 = torch.empty((3, max_batch), dtype=torch.int32, pin_memory=True)
        self._host_np = self._host_i32.numpy()
        self._host_pos = torch.empty((rows,), dtype=torch.int64, pin_memory=True)
        self._host_pos_np = self._host_pos.numpy()
        stage = max(model.max_batch_tokens, rows)
        self._ingest_slots = torch.empty((stage,), dtype=torch.int32, device=self.device)
        self._host_ingest = torch.empty((stage,), dtype=torch.int32, pin_memory=True)
        self._ingest_pos = torch.empty((stage,), dtype=torch.int64, device=self.device)
        self._host_ingest_pos = torch.empty((stage,), dtype=torch.int64, pin_memory=True)
        self._host_ingest_pos_np = self._host_ingest_pos.numpy()
        self._host_ingest_np = self._host_ingest.numpy()

        resident = sum(t.numel() * t.element_size() for t in (self.k_ctx, self.v_ctx))
        self.log(f"drafter loaded in {load_seconds:.1f}s: {self.n_layers} layers, "
                 f"block {self.block}, target layers {self.target_layers}, "
                 f"{slots} cache slots of {self.slab} tokens "
                 f"({resident / 2 ** 30:.2f} GiB)")

    # ----------------------------------------------------------------- slots #
    def acquire(self) -> int | None:
        slot = self.slots.alloc()
        if slot is not None:
            self.ctx_len[slot] = 0
            self.base_pos[slot] = 0
        return slot

    def release(self, slot: int):
        self.slots.release(slot)

    # ----------------------------------------------------------------- RoPE #
    def _rope(self, x, positions):
        """Rotate in place: bfloat16 throughout, exactly as the reference does."""
        half = self.dim // 2
        cos = self.model.cos[positions].unsqueeze(1)
        sin = self.model.sin[positions].unsqueeze(1)
        left, right = x[..., :half], x[..., half:]
        rotated_left = left * cos - right * sin
        rotated_right = right * cos + left * sin
        left.copy_(rotated_left)
        right.copy_(rotated_right)

    def _encode(self, states):
        """``encoder.fc`` then ``output_norm_enc`` over concatenated target states."""
        enc = states @ self.enc_t
        return kernels.rmsnorm(enc, self.weights.encoder_norm, self.cfg.rms_norm_eps)

    # --------------------------------------------------------------- ingest #
    def ingest(self, requests):
        """Add target hidden states to the context cache.

        ``requests`` is a list of ``(slot, states, positions)``, where ``states``
        is ``[m, hidden * len(target_layer_ids)]`` on the device and ``positions``
        is the matching int64 array of token positions.  Positions must continue
        the slot's context without a gap, which is what keeps slab index and
        token position in lockstep.
        """
        if not requests:
            return
        batch, slots_out, total = [], [], 0
        for slot, states, positions in requests:
            m = states.shape[0]
            if m == 0:
                continue
            start = int(positions[0])
            have = int(self.ctx_len[slot])
            if have == 0:
                self.base_pos[slot] = start
            else:
                expected = int(self.base_pos[slot]) + have
                if start != expected:
                    raise AssertionError(
                        f"drafter context gap on slot {slot}: got {start}, want {expected}")
            if have + m + self.block > self.slab:
                self._compact(slot, keep=self.max_ctx - m)
                have = int(self.ctx_len[slot])
            offset = slot * self.slab + have
            slots_out.append(np.arange(offset, offset + m, dtype=np.int64))
            batch.append((states, positions))
            self.ctx_len[slot] = have + m
            total += m
        if not batch:
            return
        states = batch[0][0] if len(batch) == 1 else torch.cat([b[0] for b in batch])
        positions = np.concatenate([b[1] for b in batch])
        flat_slots = np.concatenate(slots_out)
        self._host_ingest_np[:total] = flat_slots
        dev_slots = self._ingest_slots[:total]
        dev_slots.copy_(self._host_ingest[:total], non_blocking=True)
        self._host_ingest_pos_np[:total] = positions
        pos_dev = self._ingest_pos[:total]
        pos_dev.copy_(self._host_ingest_pos[:total], non_blocking=True)

        enc = self._encode(states)
        for index in range(self.n_layers):
            wt = self.wt[index]
            layer = self.weights.layers[index]
            k = (enc @ wt["k"]).view(total, self.kv_heads, self.dim)
            v = (enc @ wt["v"]).view(total, self.kv_heads, self.dim)
            k = kernels.rmsnorm(k, layer.k_norm, self.cfg.rms_norm_eps)
            self._rope(k, pos_dev)
            kernels.kv_write(k, v, self._k_flat[index], self._v_flat[index], dev_slots)

    def _compact(self, slot: int, keep: int):
        """Drop context that can no longer be inside the window."""
        keep = max(min(keep, self.max_ctx), 0)
        have = int(self.ctx_len[slot])
        if keep >= have:
            return
        drop = have - keep
        for index in range(self.n_layers):
            for pool in (self.k_ctx[index], self.v_ctx[index]):
                # Source and destination overlap, so stage through a copy
                # rather than relying on the order of a strided device copy.
                pool[slot, :keep].copy_(pool[slot, drop:drop + keep].clone())
        self.ctx_len[slot] = keep
        self.base_pos[slot] += drop

    # ---------------------------------------------------------------- draft #
    def draft(self, members):
        """Propose ``block_size - 1`` tokens for each ``(slot, anchor, position)``.

        Returns an int64 tensor ``[len(members), block_size - 1]`` on the host.
        """
        n = len(members)
        if n == 0:
            return None
        if n > self.max_batch:
            raise AssertionError(f"draft batch {n} exceeds {self.max_batch}")
        rows = n * self.block
        cfg = self.cfg

        pages = self._host_np[0, :n]
        kv_len = self._host_np[1, :n]
        for order, (slot, anchor, position) in enumerate(members):
            have = int(self.ctx_len[slot])
            if position != int(self.base_pos[slot]) + have:
                raise AssertionError(
                    f"anchor position {position} does not continue slot {slot} "
                    f"(base {int(self.base_pos[slot])} + {have})")
            pages[order] = slot
            kv_len[order] = have + self.block
            self._host_pos_np[order * self.block:(order + 1) * self.block] = \
                np.arange(position, position + self.block)
            self._noise_ids[order * self.block] = anchor
        slot_pages = self._slot_pages[:n]
        slot_pages.copy_(self._host_i32[0, :n], non_blocking=True)
        kv_len_dev = self._kv_len[:n]
        kv_len_dev.copy_(self._host_i32[1, :n], non_blocking=True)
        positions = self._positions[:rows]
        positions.copy_(self._host_pos[:rows], non_blocking=True)

        h, hn, delta = self.h[:rows], self.hn[:rows], self.delta[:rows]
        q_buf, k_buf = self.q_buf[:rows], self.k_buf[:rows]
        v_buf, attn = self.v_buf[:rows], self.attn[:rows]
        gate_up, mlp_out = self.gate_up[:rows], self.mlp_out[:rows]

        # The anchor and mask embeddings come from the target table with the
        # target's embedding normalization bypassed, which is what DFlash wants.
        kernels.embed(self._noise_ids[:rows], self.model.weights.embed,
                      cfg.rms_norm_eps, normalize=False, out=h)

        # Slab index of the block's first slot, per sequence.
        block_slots = np.concatenate([
            np.arange(slot * self.slab + int(self.ctx_len[slot]),
                      slot * self.slab + int(self.ctx_len[slot]) + self.block,
                      dtype=np.int64)
            for slot, _anchor, _position in members])
        self._host_ingest_np[:rows] = block_slots
        write_slots = self._ingest_slots[:rows]
        write_slots.copy_(self._host_ingest[:rows], non_blocking=True)

        for index in range(self.n_layers):
            wt, layer = self.wt[index], self.weights.layers[index]
            kernels.rmsnorm(h, layer.input_norm, cfg.rms_norm_eps, out=hn)
            torch.mm(hn, wt["q"], out=q_buf.view(rows, -1))
            torch.mm(hn, wt["k"], out=k_buf.view(rows, -1))
            torch.mm(hn, wt["v"], out=v_buf.view(rows, -1))
            kernels.rmsnorm(q_buf, layer.q_norm, cfg.rms_norm_eps, out=q_buf)
            kernels.rmsnorm(k_buf, layer.k_norm, cfg.rms_norm_eps, out=k_buf)
            self._rope(q_buf, positions)
            self._rope(k_buf, positions)
            k_pool, v_pool = self._k_flat[index], self._v_flat[index]
            kernels.kv_write(k_buf, v_buf, k_pool, v_pool, write_slots)
            paged_attention(
                q_buf, attn.view(rows, self.heads, self.dim),
                self.k_ctx[index], self.v_ctx[index], slot_pages,
                self._blk_seq[:n], self._blk_t0[:n], self._qo[:n + 1],
                kv_len_dev, self._page_base[:n + 1],
                sm_scale=self.sm_scale, window=self.window + 1,
                n_kv_heads=self.kv_heads, group=self.group, head_dim=self.dim,
                page_size=self.slab, block_t=self.block, block_n=self.block_n,
                causal=False, num_warps=8)
            torch.mm(attn, wt["o"], out=delta)
            h += delta
            kernels.rmsnorm(h, layer.post_attn_norm, cfg.rms_norm_eps, out=hn)
            torch.mm(hn, wt["gate_up"], out=gate_up)
            kernels.swiglu(gate_up, out=mlp_out)
            torch.mm(mlp_out, wt["down"], out=delta)
            h += delta

        kernels.rmsnorm(h, self.weights.final_norm, cfg.rms_norm_eps, out=hn)
        n_rows = n * self.n_spec
        picked = self.rows_buf[:n_rows]
        torch.index_select(hn, 0, self._spec_rows[:n_rows], out=picked)
        logits = self.logits[:n_rows]
        torch.mm(picked, self.model.lm_head_t, out=logits)
        return logits.argmax(dim=-1).view(n, self.n_spec)

    # --------------------------------------------------------------- warmup #
    def warmup(self, batches=(1, 2, 4, 8, 16, 24, 32)):
        """Compile every kernel shape the drafter will use before serving."""
        started = time.time()
        hidden = self.cfg.hidden_size * len(self.target_layers)
        held = []
        want = min(self.max_batch, self.slots.n_free)
        while len(held) < want:
            slot = self.acquire()
            if slot is None:
                break
            held.append(slot)
        if not held:
            return 0.0
        for m in (1, 2, 16, 128, 512):
            states = torch.zeros((m, hidden), dtype=torch.bfloat16, device=self.device)
            for slot in held:
                self.ctx_len[slot] = 0
                self.base_pos[slot] = 0
            self.ingest([(slot, states, np.arange(m, dtype=np.int64)) for slot in held])
        sizes = sorted({min(b, len(held)) for b in batches} | {1})
        for n in sizes:
            self.draft([(slot, 0, int(self.base_pos[slot]) + int(self.ctx_len[slot]))
                        for slot in held[:n]])
        for slot in held:
            self.ctx_len[slot] = 0
            self.base_pos[slot] = 0
            self.release(slot)
        torch.cuda.synchronize(self.device)
        return time.time() - started
