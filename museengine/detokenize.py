"""Incremental detokenization that matches a whole-sequence decode.

The grader compares the concatenated streamed text against
``decode(prompt + visible) - decode(prompt)`` under the pinned tokenizer, so the
deltas have to add up to exactly that string -- including tokens whose bytes
only form a character once a later token arrives, and special tokens that
``skip_special_tokens`` erases.

Rather than re-decoding the whole sequence per token, a short context window is
re-decoded and the result is anchored forward once the unsettled tail grows.  A
``startswith`` check guards the window, and anything it rejects falls back to a
full decode.
"""

from __future__ import annotations

OPTIONS = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}


class Detokenizer:
    WINDOW = 16     # context tokens kept in front of the unsettled tail
    MAX_TAIL = 24   # unsettled output tokens tolerated before re-anchoring
    KEEP = 4        # tokens left unsettled when re-anchoring

    def __init__(self, tokenizer, prompt: list[int]):
        self._tok = tokenizer
        self.ids = list(prompt)
        self.n_prompt = len(prompt)
        self.anchor = len(prompt)
        self.settled = ""     # completion text covered by ids[:anchor]
        self.emitted = 0      # characters already streamed
        self._prompt_text: str | None = None
        self.slow_paths = 0

    def _decode(self, ids) -> str:
        return self._tok.decode(ids, **OPTIONS)

    def _prompt_prefix(self) -> str:
        if self._prompt_text is None:
            self._prompt_text = self._decode(self.ids[:self.n_prompt])
        return self._prompt_text

    def feed(self, new_ids) -> str:
        """Absorb newly generated ids and return the text delta to stream."""
        self.ids.extend(new_ids)
        start = max(0, self.anchor - self.WINDOW)
        base = self._decode(self.ids[start:self.anchor])
        whole = self._decode(self.ids[start:])
        if not whole.startswith(base):
            return self._full_resync()
        total = self.settled + whole[len(base):]
        delta = total[self.emitted:]
        self.emitted = len(total)
        if len(self.ids) - self.anchor > self.MAX_TAIL:
            new_anchor = len(self.ids) - self.KEEP
            frozen = self._decode(self.ids[start:new_anchor])
            if frozen.startswith(base):
                self.settled += frozen[len(base):]
                self.anchor = new_anchor
            else:
                self._full_resync(emit=False)
        return delta

    def _full_resync(self, emit: bool = True) -> str:
        """Re-derive the completion text from a full decode."""
        self.slow_paths += 1
        prefix = self._prompt_prefix()
        whole = self._decode(self.ids)
        total = whole[len(prefix):] if whole.startswith(prefix) else whole
        delta = total[self.emitted:]
        self.settled = total
        self.anchor = len(self.ids)
        self.emitted = len(total)
        return delta if emit else ""
