"""Continuous batching scheduler.

Each step is a ragged batch: every running sequence with a pending token joins,
and whatever token budget is left goes to prompt chunks.  Decodes therefore
ride along with prefill instead of waiting behind it, which keeps time per
output token close to the memory-bound floor of a single decode pass.

Sequences that cannot get a KV page are preempted and recomputed later.  That
is safe under greedy decoding: replaying ``prompt + tokens already streamed``
reproduces the same state the cache held.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .attention import plan_blocks
from .model import StepInput


@dataclass
class Sequence:
    rid: str
    prompt: list[int]
    max_tokens: int
    stop_ids: frozenset[int]
    arrived: float
    tokens: list[int] = field(default_factory=list)
    n_prompt: int = 0
    n_computed: int = 0
    output: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    queue: asyncio.Queue | None = None
    pages_full: list[int] = field(default_factory=list)
    pages_slide: list[int] = field(default_factory=list)
    slide_base_block: int = 0
    scheduled: int = 0           # tokens charged to the step in flight
    waited_steps: int = 0        # consecutive steps passed over while prefilling
    preemptions: int = 0
    first_token_at: float | None = None

    def __post_init__(self):
        self.tokens = list(self.prompt)
        self.n_prompt = len(self.prompt)

    @property
    def pending(self) -> int:
        return len(self.tokens) - self.n_computed

    @property
    def done(self) -> bool:
        return self.finish_reason is not None


class Engine:
    def __init__(self, model, *, max_batch_tokens=640, prefill_tokens=512,
                 max_seqs=96, page_margin=24, min_prefill_chunk=128,
                 starve_steps=48, cuda_graphs=True, log=print, drafter=None,
                 spec_tokens=0):
        self.model = model
        self.cache = model.cache
        self.page_size = model.page_size
        self.window = model.cfg.sliding_window
        self.max_batch_tokens = max_batch_tokens
        self.prefill_tokens = prefill_tokens
        self.max_seqs = max_seqs
        self.page_margin = page_margin
        self.min_prefill_chunk = min_prefill_chunk
        self.starve_steps = starve_steps
        self.cuda_graphs = cuda_graphs
        self.log = log
        self.drafter = drafter
        self.spec_tokens = spec_tokens

        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self._wakeup = asyncio.Event()
        self._closing = False
        self.stats = {"steps": 0, "prefill_tokens": 0, "decode_tokens": 0,
                      "preemptions": 0, "requests": 0, "finished": 0,
                      "step_seconds": 0.0, "max_running": 0}

        device = model.device
        width = max_batch_tokens
        seats = max_seqs
        # One pinned staging block, one host->device copy per step.  Offsets:
        # tokens | positions | slots_full | slots_slide | logit rows |
        # block->seq | block->token offset | qo_indptr | page bases | kv lens.
        self._W = width
        self._layout = {
            "tokens": (0, width), "positions": (width, width),
            "slots_f": (2 * width, width), "slots_s": (3 * width, width),
            "rows": (4 * width, width), "blk_seq": (5 * width, width),
            "blk_t0": (6 * width, width),
            "qo": (7 * width, seats + 1),
            "base_f": (7 * width + seats + 1, seats + 1),
            "len_f": (7 * width + 2 * seats + 2, seats),
            "base_s": (7 * width + 3 * seats + 2, seats + 1),
            "len_s": (7 * width + 4 * seats + 3, seats),
        }
        size = 7 * width + 5 * seats + 4
        self._host_ints = torch.empty(size, dtype=torch.int32, pin_memory=True)
        self._dev_ints = torch.empty(size, dtype=torch.int32, device=device)
        self._host_np = self._host_ints.numpy()
        self._idx_f_host = torch.empty(self.cache.alloc_full.total, dtype=torch.int32,
                                       pin_memory=True)
        self._idx_s_host = torch.empty(self.cache.alloc_slide.total, dtype=torch.int32,
                                       pin_memory=True)
        self._idx_f_dev = torch.empty_like(self._idx_f_host, device=device)
        self._idx_s_dev = torch.empty_like(self._idx_s_host, device=device)
        self._idx_f_np, self._idx_s_np = self._idx_f_host.numpy(), self._idx_s_host.numpy()
        self._out_host = torch.empty(max(max_seqs, width), dtype=torch.int64, pin_memory=True)
        # Padding rows for graph-captured decode steps attend to a reserved
        # page each pool keeps aside.  Their hidden states are identical and
        # never feed a real row, because every kernel here is row-local.
        self._scratch_full = self.cache.alloc_full.alloc(1)[0]
        self._scratch_slide = self.cache.alloc_slide.alloc(1)[0]
        for pool in (self.cache.k_full, self.cache.v_full):
            pool[:, self._scratch_full].zero_()
        for pool in (self.cache.k_slide, self.cache.v_slide):
            pool[:, self._scratch_slide].zero_()

    # ---------------------------------------------------------------- submit #
    def submit(self, seq: Sequence):
        self.waiting.append(seq)
        self.stats["requests"] += 1
        self._wakeup.set()

    def close(self):
        self._closing = True
        self._wakeup.set()

    # ------------------------------------------------------------ page logic #
    def _needed_full_pages(self, upto: int) -> int:
        return -(-upto // self.page_size)

    def _slide_first_block(self, q_start: int) -> int:
        return max(0, (q_start - self.window + 1) // self.page_size)

    def _grow(self, seq: Sequence, q_start: int, upto: int) -> bool:
        """Make sure both pools cover ``[.., upto)`` for a query run at ``q_start``."""
        page = self.page_size
        need_full = self._needed_full_pages(upto) - len(seq.pages_full)
        first = self._slide_first_block(q_start)
        drop = min(first - seq.slide_base_block, len(seq.pages_slide))
        if drop > 0:
            self.cache.alloc_slide.release(seq.pages_slide[:drop])
            del seq.pages_slide[:drop]
            seq.slide_base_block += drop
        have_end = seq.slide_base_block + len(seq.pages_slide)
        need_slide = self._needed_full_pages(upto) - have_end
        if need_full > self.cache.alloc_full.n_free or need_slide > self.cache.alloc_slide.n_free:
            return False
        if need_full > 0:
            seq.pages_full.extend(self.cache.alloc_full.alloc(need_full))
        if need_slide > 0:
            if not seq.pages_slide:
                seq.slide_base_block = first
                need_slide = self._needed_full_pages(upto) - first
            seq.pages_slide.extend(self.cache.alloc_slide.alloc(need_slide))
        return True

    def _release(self, seq: Sequence):
        if seq.pages_full:
            self.cache.alloc_full.release(seq.pages_full)
            seq.pages_full = []
        if seq.pages_slide:
            self.cache.alloc_slide.release(seq.pages_slide)
            seq.pages_slide = []
        seq.slide_base_block = 0

    def _preempt_newest(self, protect: set[str]) -> bool:
        for seq in reversed(self.running):
            if seq.rid in protect:
                continue
            self._release(seq)
            seq.n_computed = 0
            seq.preemptions += 1
            self.running.remove(seq)
            self.waiting.insert(0, seq)
            self.stats["preemptions"] += 1
            return True
        return False

    def _admission_pages(self, seq: Sequence) -> tuple[int, int]:
        upto = len(seq.tokens)
        full = self._needed_full_pages(upto) + self.page_margin
        slide = min(self._needed_full_pages(upto),
                    self.window // self.page_size + 2) + 2
        return full, slide

    # ------------------------------------------------------------ build step #
    def _select(self) -> list[tuple[Sequence, int]]:
        """Pick this step's members: every pending decode, then prompt chunks.

        Decodes are close to free -- the step has to read all 55.8 GiB of
        weights either way -- so they always join.  The remaining token budget
        goes to prompts shortest-remaining-first, which is what keeps a 400-token
        function call from queueing behind a 16k-token multi-turn prompt.  A
        sequence either gets a chunk worth scheduling or waits for the next
        step, because trickling a prompt through in 8-token slices turns one
        prefill into fifty steps of time to first token.  Sequences passed over
        for ``starve_steps`` steps move to the front so long prompts still land.
        """
        members: list[tuple[Sequence, int]] = []
        budget = self.max_batch_tokens
        prefill_left = self.prefill_tokens

        for seq in self.running:
            if seq.pending == 1 and budget > 0:
                members.append((seq, 1))
                budget -= 1

        candidates = [(False, seq) for seq in self.running if seq.pending > 1]
        candidates += [(True, seq) for seq in self.waiting]
        candidates.sort(key=lambda item: (-(item[1].waited_steps // self.starve_steps),
                                          item[1].pending))

        seats = self.max_seqs - len(self.running)
        admitted: list[Sequence] = []
        served: set[int] = set()
        for is_new, seq in candidates:
            room = min(budget, prefill_left)
            if room <= 0:
                break
            take = min(seq.pending, room)
            if take < min(seq.pending, self.min_prefill_chunk):
                continue
            if is_new:
                if seats <= 0:
                    continue
                need_full, need_slide = self._admission_pages(seq)
                if (need_full > self.cache.alloc_full.n_free
                        or need_slide > self.cache.alloc_slide.n_free):
                    continue
                seats -= 1
                admitted.append(seq)
            members.append((seq, take))
            served.add(id(seq))
            budget -= take
            prefill_left -= take

        for seq in admitted:
            self.waiting.remove(seq)
            self.running.append(seq)
        for _is_new, seq in candidates:
            seq.waited_steps = 0 if id(seq) in served else seq.waited_steps + 1
        return members

    def build_step(self):
        members = self._select()
        if not members:
            return None, []
        protect = {seq.rid for seq, _ in members}
        kept: list[tuple[Sequence, int]] = []
        for seq, take in members:
            start = seq.n_computed
            while not self._grow(seq, start, start + take):
                if not self._preempt_newest(protect):
                    break
            else:
                kept.append((seq, take))
                continue
            # Preemption freed nothing.  If anything else is resident, defer
            # this sequence and retry once the cache drains; if it is alone and
            # still does not fit, it never will, so fail it rather than
            # wedging the loop.
            if kept or self.running != [seq]:
                if seq in self.running:
                    self.running.remove(seq)
                    self.waiting.insert(0, seq)
            else:
                self.log(f"KV cache cannot hold {seq.rid} "
                         f"({len(seq.tokens)} tokens) on its own; failing it")
                self.abort(seq)
        if not kept:
            return None, []
        pad_to = None
        if self.cuda_graphs and all(take == 1 for _, take in kept):
            pad_to = self.model.bucket_for(len(kept))
        return self._encode(kept, pad_to), kept

    def _view(self, name: str, count: int):
        offset, capacity = self._layout[name]
        if count > capacity:
            raise AssertionError(f"{name} needs {count} slots, capacity {capacity}")
        return self._host_np[offset:offset + count]

    def _dev(self, name: str, count: int):
        offset, _capacity = self._layout[name]
        return self._dev_ints[offset:offset + count]

    def _encode(self, members: list[tuple[Sequence, int]], pad_to: int | None = None):
        page = self.page_size
        real = len(members)
        decode_only = all(take == 1 for _, take in members)
        block_t = 1 if decode_only else self.model.prefill_block_t
        batch = max(pad_to, real) if (pad_to and decode_only) else real
        total = sum(take for _, take in members) + (batch - real)

        tokens = self._view("tokens", total)
        positions = self._view("positions", total)
        slots_f = self._view("slots_f", total)
        slots_s = self._view("slots_s", total)
        rows = self._view("rows", batch)
        qo = self._view("qo", batch + 1)
        base_f = self._view("base_f", batch + 1)
        base_s = self._view("base_s", batch + 1)
        len_f = self._view("len_f", batch)
        len_s = self._view("len_s", batch)
        idx_f, idx_s = self._idx_f_np, self._idx_s_np

        cursor = off_f = off_s = n_rows = 0
        q_lens = np.ones(batch, dtype=np.int64)
        for order in range(batch):
            if order < real:
                seq, take = members[order]
                start = seq.n_computed
                end = start + take
                pos = np.arange(start, end, dtype=np.int64)
                tokens[cursor:cursor + take] = seq.tokens[start:end]
                positions[cursor:cursor + take] = pos
                blocks = pos // page
                full_pages = np.asarray(seq.pages_full, dtype=np.int64)
                slide_pages = np.asarray(seq.pages_slide, dtype=np.int64)
                slots_f[cursor:cursor + take] = full_pages[blocks] * page + pos % page
                slots_s[cursor:cursor + take] = (
                    slide_pages[blocks - seq.slide_base_block] * page + pos % page)
                n_full = self._needed_full_pages(end)
                n_slide = n_full - seq.slide_base_block
                idx_f[off_f:off_f + n_full] = full_pages[:n_full]
                idx_s[off_s:off_s + n_slide] = slide_pages[:n_slide]
                qo[order] = cursor
                q_lens[order] = take
                base_f[order] = off_f
                base_s[order] = off_s
                len_f[order] = end
                len_s[order] = end - seq.slide_base_block * page
                off_f += n_full
                off_s += n_slide
                if end == len(seq.tokens):
                    rows[n_rows] = cursor + take - 1
                    n_rows += 1
                seq.scheduled = take
                cursor += take
            else:
                tokens[cursor] = 0
                positions[cursor] = 0
                slots_f[cursor] = self._scratch_full * page
                slots_s[cursor] = self._scratch_slide * page
                idx_f[off_f] = self._scratch_full
                idx_s[off_s] = self._scratch_slide
                qo[order] = cursor
                base_f[order] = off_f
                base_s[order] = off_s
                len_f[order] = 1
                len_s[order] = 1
                rows[n_rows] = cursor
                n_rows += 1
                off_f += 1
                off_s += 1
                cursor += 1
        qo[batch] = cursor
        base_f[batch] = off_f
        base_s[batch] = off_s

        blk_seq, blk_t0 = plan_blocks(q_lens, block_t)
        n_blocks = blk_seq.size
        self._view("blk_seq", n_blocks)[:] = blk_seq
        self._view("blk_t0", n_blocks)[:] = blk_t0

        self._dev_ints.copy_(self._host_ints, non_blocking=True)
        self._idx_f_dev[:off_f].copy_(self._idx_f_host[:off_f], non_blocking=True)
        self._idx_s_dev[:off_s].copy_(self._idx_s_host[:off_s], non_blocking=True)

        return StepInput(
            n_tokens=total, n_seqs=batch, n_blocks=n_blocks, block_t=block_t,
            token_ids=self._dev("tokens", total),
            positions=self._dev("positions", total),
            slots_full=self._dev("slots_f", total),
            slots_slide=self._dev("slots_s", total),
            logits_rows=self._dev("rows", n_rows),
            blk_seq=self._dev("blk_seq", n_blocks),
            blk_t0=self._dev("blk_t0", n_blocks),
            qo_indptr=self._dev("qo", batch + 1),
            page_base_full=self._dev("base_f", batch + 1),
            kv_len_full=self._dev("len_f", batch),
            kv_indices_full=self._idx_f_dev[:off_f],
            page_base_slide=self._dev("base_s", batch + 1),
            kv_len_slide=self._dev("len_s", batch),
            kv_indices_slide=self._idx_s_dev[:off_s],
            decode_only=decode_only,
            padded_to=batch if (pad_to is not None and decode_only) else None,
        )

    # ------------------------------------------------------------ CUDA graph #
    BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96)

    def capture_graphs(self):
        """Record decode graphs for padded batch sizes up to ``max_seqs``."""
        if not self.cuda_graphs:
            return
        buckets = [b for b in self.BUCKETS if b <= self.max_seqs]
        if self.max_seqs not in buckets:
            buckets.append(self.max_seqs)
        self.model.capture_decode_graphs(
            lambda size: self._encode([], pad_to=size), buckets, log=self.log)

    # ------------------------------------------------------------------ loop #
    async def run(self):
        while not self._closing:
            step, members = self.build_step()
            if step is None:
                self._wakeup.clear()
                if not self.running and not self.waiting:
                    await self._wakeup.wait()
                else:
                    # Nothing schedulable despite pending work: back off briefly
                    # rather than spinning the event loop.
                    await asyncio.sleep(0.002)
                continue
            started = time.perf_counter()
            produced = sum(1 for seq, take in members
                           if seq.n_computed + take == len(seq.tokens))
            try:
                if step.padded_to is not None:
                    new_tokens = self.model.replay(step.padded_to)[:produced]
                else:
                    new_tokens, _ = self.model.forward(step)
                host = self._out_host[:produced]
                host.copy_(new_tokens, non_blocking=True)
                event = torch.cuda.Event()
                event.record()
                while not event.query():
                    await asyncio.sleep(0)
                sampled = host.tolist()
            except Exception as exc:          # one bad step must not end the loop
                self.stats["failed_steps"] = self.stats.get("failed_steps", 0) + 1
                self.log(f"step failed ({type(exc).__name__}: {exc}); "
                         f"failing its {len(members)} sequences")
                for seq, _take in members:
                    self.abort(seq)
                self._wakeup.set()
                await asyncio.sleep(0)
                continue
            self.stats["step_seconds"] += time.perf_counter() - started
            self.stats["steps"] += 1
            self._commit(members, sampled)

    def _commit(self, members, sampled: list[int]):
        now = time.perf_counter()
        cursor = 0
        prefill = decode = 0
        for seq, take in members:
            produced = seq.n_computed + take == len(seq.tokens)
            seq.n_computed += take
            if take == 1:
                decode += 1
            else:
                prefill += take
            if not produced:
                continue
            token = int(sampled[cursor])
            cursor += 1
            seq.output.append(token)
            seq.tokens.append(token)
            if seq.first_token_at is None:
                seq.first_token_at = now
            if token in seq.stop_ids:
                seq.finish_reason = "stop"
            elif len(seq.output) >= seq.max_tokens:
                seq.finish_reason = "length"
            if seq.queue is not None:
                seq.queue.put_nowait((token, seq.finish_reason))
        self.stats["prefill_tokens"] += prefill
        self.stats["decode_tokens"] += decode
        self.stats["max_running"] = max(self.stats["max_running"], len(self.running))
        for seq in [s for s in self.running if s.done]:
            self._release(seq)
            self.running.remove(seq)
            self.stats["finished"] += 1
        self._wakeup.set()

    def abort(self, seq: Sequence):
        if seq in self.running:
            self._release(seq)
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        if seq.finish_reason is None:
            seq.finish_reason = "abort"
            if seq.queue is not None:
                seq.queue.put_nowait((None, "abort"))
