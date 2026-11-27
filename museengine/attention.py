"""Paged grouped-query attention in Triton.

FlashInfer is an allowed dependency, but its FA2 paged kernels JIT-compile C++
with ``nvcc`` and the pinned ``cuda-toolkit`` wheel ships no ``nvcc``.  Relying
on it would make startup depend on a CUDA toolchain that may not exist in the
grading container, so attention is written in Triton like the rest of this
engine's kernels; Triton compiles through its own backend with no toolchain.

One kernel covers prefill, chunked prefill and decode.  A program owns a block
of query tokens for a single KV head together with every query head that shares
it, so the KV cache is read once per block regardless of the 16:1 grouped-query
ratio.  Masking is purely a function of the query-key distance, which is what
lets the sliding-window pool pass a page list that starts part-way into the
sequence.
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _paged_attention_kernel(
    Q, OUT, K_POOL, V_POOL, KV_INDICES,
    BLK_SEQ, BLK_T0, QO_INDPTR, KV_LEN, KV_PAGE_BASE,
    scale_log2,
    HQ: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, CAUSAL: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr,
):
    block = tl.program_id(0)
    kv_head = tl.program_id(1)

    seq = tl.load(BLK_SEQ + block)
    t0 = tl.load(BLK_T0 + block)
    q_start = tl.load(QO_INDPTR + seq)
    q_len = tl.load(QO_INDPTR + seq + 1) - q_start
    kv_len = tl.load(KV_LEN + seq)
    page_base = tl.load(KV_PAGE_BASE + seq)

    rows = tl.arange(0, BLOCK_T * GROUP)
    row_t = rows // GROUP
    row_h = rows % GROUP
    valid = (t0 + row_t) < q_len
    lanes = tl.arange(0, D)

    q_rows = (q_start + t0 + row_t).to(tl.int64) * (HQ * D) \
        + (kv_head * GROUP + row_h).to(tl.int64) * D
    q = tl.load(Q + q_rows[:, None] + lanes[None, :], mask=valid[:, None], other=0.0)

    first_pos = kv_len - q_len + t0
    q_pos = first_pos + row_t
    if CAUSAL:
        hi = tl.minimum(kv_len, first_pos + BLOCK_T)
    else:
        # The drafter's diffusion window attends bidirectionally, so every key
        # in the sequence is a candidate regardless of the query position.
        hi = kv_len
    if WINDOW > 0:
        lo = (tl.maximum(first_pos - (WINDOW - 1), 0) // BLOCK_N) * BLOCK_N
    else:
        lo = 0

    neg_inf = -float("inf")
    acc = tl.zeros((BLOCK_T * GROUP, D), dtype=tl.float32)
    running_max = tl.full((BLOCK_T * GROUP,), -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros((BLOCK_T * GROUP,), dtype=tl.float32)

    for start in range(lo, hi, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_range = cols < hi
        pages = tl.load(KV_INDICES + page_base + cols // PAGE, mask=in_range, other=0)
        kv_rows = pages.to(tl.int64) * (PAGE * HKV * D) \
            + (cols % PAGE).to(tl.int64) * (HKV * D) + kv_head * D
        if CAUSAL:
            keep = in_range[None, :] & (cols[None, :] <= q_pos[:, None])
        else:
            keep = in_range[None, :]
        if WINDOW > 0:
            keep = keep & (cols[None, :] > q_pos[:, None] - WINDOW)
            if not CAUSAL:
                keep = keep & (cols[None, :] < q_pos[:, None] + WINDOW)

        k = tl.load(K_POOL + kv_rows[:, None] + lanes[None, :],
                    mask=in_range[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k)) * scale_log2
        logits = tl.where(keep, logits, neg_inf)

        new_max = tl.maximum(running_max, tl.max(logits, axis=1))
        anchor = tl.where(new_max == neg_inf, 0.0, new_max)
        probs = tl.where(keep, tl.exp2(logits - anchor[:, None]), 0.0)
        rescale = tl.where(running_max == neg_inf, 0.0, tl.exp2(running_max - anchor))
        running_sum = running_sum * rescale + tl.sum(probs, axis=1)
        v = tl.load(V_POOL + kv_rows[:, None] + lanes[None, :],
                    mask=in_range[:, None], other=0.0)
        acc = acc * rescale[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        running_max = new_max

    out = acc / tl.where(running_sum == 0.0, 1.0, running_sum)[:, None]
    tl.store(OUT + q_rows[:, None] + lanes[None, :], out.to(tl.bfloat16),
             mask=valid[:, None])


class BlockPlan:
    """Host-side mapping from Triton program index to (sequence, token block)."""

    __slots__ = ("block_t", "n_blocks", "seq", "t0")

    def __init__(self, block_t: int, n_blocks: int, seq, t0):
        self.block_t = block_t
        self.n_blocks = n_blocks
        self.seq = seq
        self.t0 = t0


def plan_blocks(q_lens: np.ndarray, block_t: int) -> tuple[np.ndarray, np.ndarray]:
    counts = -(-q_lens // block_t)
    total = int(counts.sum())
    seq = np.repeat(np.arange(len(q_lens), dtype=np.int32), counts)
    starts = np.concatenate(([0], np.cumsum(counts)))[:-1]
    offsets = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
    return seq, (offsets * block_t).astype(np.int32)


def paged_attention(q, out, k_pool, v_pool, kv_indices, blk_seq, blk_t0,
                    qo_indptr, kv_len, kv_page_base, *, sm_scale, window,
                    n_kv_heads, group, head_dim, page_size, block_t, block_n,
                    causal=True, num_warps=4, num_stages=2):
    """Run paged attention for one layer.

    ``q`` and ``out`` are ``[tokens, n_q_heads, head_dim]``; the pools are
    ``[pages, page_size, n_kv_heads, head_dim]``.  ``window`` is the inclusive
    sliding-window size (0 for full attention).
    """
    _paged_attention_kernel[(blk_seq.numel(), n_kv_heads)](
        q, out, k_pool, v_pool, kv_indices,
        blk_seq, blk_t0, qo_indptr, kv_len, kv_page_base,
        sm_scale * LOG2E,
        HQ=n_kv_heads * group, HKV=n_kv_heads, GROUP=group, D=head_dim,
        PAGE=page_size, WINDOW=window, CAUSAL=causal,
        BLOCK_T=block_t, BLOCK_N=block_n,
        num_warps=num_warps, num_stages=num_stages,
    )
