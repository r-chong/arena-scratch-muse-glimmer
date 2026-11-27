"""Paged KV cache for the hybrid sliding/full attention stack.

The decoder alternates three sliding-window layers with one full-attention
layer, so the cache is split into two pools with independent page tables:

* the **full** pool grows with the sequence;
* the **sliding** pool only retains pages that can still be inside a 2048-token
  window, which bounds it at ~2 KiB of context per sequence per layer.

A page is shared by every layer in its pool, so one allocation covers all of
them.  Because sliding-window masking depends only on the distance between a
query and a key, handing the kernel a page list that starts part-way into the
sequence is exactly equivalent to handing it the whole sequence.
"""

from __future__ import annotations

import numpy as np
import torch


class PageAllocator:
    """LIFO free list over page indices."""

    def __init__(self, total: int):
        self.total = total
        self._free = list(range(total - 1, -1, -1))

    @property
    def n_free(self) -> int:
        return len(self._free)

    def alloc(self, count: int) -> list[int]:
        if count > len(self._free):
            raise MemoryError(f"out of KV pages: wanted {count}, have {len(self._free)}")
        taken = self._free[-count:]
        del self._free[-count:]
        return taken

    def release(self, pages: list[int]):
        self._free.extend(pages)


class KVCache:
    def __init__(self, config, device, page_size: int, pages_full: int, pages_slide: int):
        self.config = config
        self.page_size = page_size
        self.device = device
        self.full_layers = config.full_layers
        self.sliding_layers = config.sliding_layers
        self.window = config.sliding_window
        heads, dim = config.num_key_value_heads, config.head_dim

        def pool(n_layers: int, n_pages: int):
            shape = (n_layers, n_pages, page_size, heads, dim)
            return (torch.empty(shape, dtype=torch.bfloat16, device=device),
                    torch.empty(shape, dtype=torch.bfloat16, device=device))

        self.k_full, self.v_full = pool(len(self.full_layers), pages_full)
        self.k_slide, self.v_slide = pool(len(self.sliding_layers), pages_slide)
        self.alloc_full = PageAllocator(pages_full)
        self.alloc_slide = PageAllocator(pages_slide)
        # layer index -> (is_sliding, index within its pool)
        self.layer_slot = {}
        for slot, layer in enumerate(self.full_layers):
            self.layer_slot[layer] = (False, slot)
        for slot, layer in enumerate(self.sliding_layers):
            self.layer_slot[layer] = (True, slot)

    @property
    def bytes_per_full_page(self) -> int:
        """Key and value bytes one page costs, across every layer sharing it."""
        return (2 * len(self.full_layers) * self.k_full[0, 0].numel()
                * self.k_full.element_size())

    @property
    def bytes_per_slide_page(self) -> int:
        return (2 * len(self.sliding_layers) * self.k_slide[0, 0].numel()
                * self.k_slide.element_size())

    def pool_for(self, layer: int):
        sliding, slot = self.layer_slot[layer]
        if sliding:
            return self.k_slide[slot], self.v_slide[slot]
        return self.k_full[slot], self.v_full[slot]

    def describe(self) -> dict:
        return {
            "page_size": self.page_size,
            "pages_full": self.alloc_full.total,
            "pages_slide": self.alloc_slide.total,
            "full_tokens": self.alloc_full.total * self.page_size,
            "slide_tokens": self.alloc_slide.total * self.page_size,
            "gib": round((self.alloc_full.total * self.bytes_per_full_page
                          + self.alloc_slide.total * self.bytes_per_slide_page) / 2 ** 30, 2),
        }


def plan_pool_sizes(free_bytes: int, page_size: int, n_full: int, n_slide: int,
                    heads: int, dim: int, window: int, max_seqs: int,
                    reserve_bytes: int) -> tuple[int, int]:
    """Split the KV budget so the sliding pool can always back ``max_seqs``."""
    per_token = 2 * heads * dim * 2  # key + value, bfloat16
    full_page = n_full * page_size * per_token
    slide_page = n_slide * page_size * per_token
    budget = max(free_bytes - reserve_bytes, 0)
    # A sequence's sliding window never needs more than this many pages, even
    # mid-prefill when the chunk's queries span several pages.
    slide_per_seq = window // page_size + 2
    pages_slide = slide_per_seq * max_seqs
    if pages_slide * slide_page > budget * 0.6:
        pages_slide = max(int(budget * 0.6) // slide_page, slide_per_seq)
    pages_full = max((budget - pages_slide * slide_page) // full_page, 64)
    return int(pages_full), int(pages_slide)


class SequencePages:
    """Per-sequence page bookkeeping for both pools."""

    __slots__ = ("full", "slide", "slide_base_block")

    def __init__(self):
        self.full: list[int] = []
        self.slide: list[int] = []
        self.slide_base_block: int = 0

    def full_slots(self, positions: np.ndarray, page_size: int) -> np.ndarray:
        blocks = positions // page_size
        return np.asarray(self.full, dtype=np.int64)[blocks] * page_size + positions % page_size

    def slide_slots(self, positions: np.ndarray, page_size: int) -> np.ndarray:
        blocks = positions // page_size - self.slide_base_block
        return np.asarray(self.slide, dtype=np.int64)[blocks] * page_size + positions % page_size
