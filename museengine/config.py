"""Model geometry for the Muse Glimmer text decoder.

Parsed straight from the checkpoint's ``config.json``; nothing is hardcoded so a
different pinned revision would still load.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MuseConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    post_norm_eps: float
    sliding_window: int
    layer_types: tuple[str, ...]
    layer_rope_theta: tuple[float, ...]
    rope_theta: float
    qk_scale_factor: float
    output_multiplier: float
    final_logit_softcapping: float
    max_position_embeddings: int
    bos_token_id: int
    eos_token_ids: tuple[int, ...]

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def sliding_layers(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == "sliding_attention")

    @property
    def full_layers(self) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t != "sliding_attention")

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "MuseConfig":
        raw = json.loads((Path(path) / "config.json").read_text())
        text = raw["text_config"]
        rope = text.get("rope_parameters") or {}
        generation = Path(path) / "generation_config.json"
        eos: tuple[int, ...] = (text["eos_token_id"],)
        if generation.is_file():
            value = json.loads(generation.read_text()).get("eos_token_id", text["eos_token_id"])
            eos = tuple(value) if isinstance(value, list) else (value,)
        return cls(
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            num_hidden_layers=text["num_hidden_layers"],
            num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"],
            head_dim=text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"],
            vocab_size=text["vocab_size"],
            rms_norm_eps=float(text["rms_norm_eps"]),
            post_norm_eps=float(text.get("post_norm_eps", text["rms_norm_eps"])),
            sliding_window=int(text["sliding_window"]),
            layer_types=tuple(text["layer_types"]),
            layer_rope_theta=tuple(float(v) for v in text["layer_rope_theta"]),
            rope_theta=float(rope.get("rope_theta", 10000.0)),
            qk_scale_factor=float(text["qk_scale_factor"]),
            output_multiplier=float(text["output_multiplier"]),
            final_logit_softcapping=float(text["final_logit_softcapping"]),
            max_position_embeddings=int(text["max_position_embeddings"]),
            bos_token_id=int(text["bos_token_id"]),
            eos_token_ids=eos,
        )


@dataclass(frozen=True)
class DrafterConfig:
    """Geometry of the official DFlash assistant."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    layer_types: tuple[str, ...]
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "DrafterConfig":
        raw = json.loads((Path(path) / "config.json").read_text())
        rope = raw.get("rope_parameters") or {}
        return cls(
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"],
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(rope.get("rope_theta", 10000.0)),
            sliding_window=int(raw["sliding_window"]),
            layer_types=tuple(raw["layer_types"]),
            block_size=int(raw["block_size"]),
            mask_token_id=int(raw["mask_token_id"]),
            target_layer_ids=tuple(raw["target_layer_ids"]),
        )
