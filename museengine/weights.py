"""Load the pinned BF16 checkpoint straight into fused GPU buffers.

Only the text decoder is read: the vision tower, adapter and projection are
3.8 GiB of parameters this server never touches, so they stay on disk.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from .config import DrafterConfig, MuseConfig


@dataclass
class LayerWeights:
    qkvg: torch.Tensor          # [q_dim + 2 * kv_dim + q_dim, hidden]
    o: torch.Tensor             # [hidden, q_dim]
    gate_up: torch.Tensor       # [2 * intermediate, hidden]
    down: torch.Tensor          # [hidden, intermediate]
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    pre_ff_norm: torch.Tensor
    post_ff_norm: torch.Tensor


@dataclass
class ModelWeights:
    embed: torch.Tensor
    lm_head: torch.Tensor
    final_norm: torch.Tensor
    layers: list[LayerWeights]


class _Shards:
    """Keyed access to a sharded safetensors checkpoint."""

    def __init__(self, path: Path):
        index = path / "model.safetensors.index.json"
        if index.is_file():
            self._map = json.loads(index.read_text())["weight_map"]
        else:
            self._map = dict.fromkeys(
                _keys_of(path / "model.safetensors"), "model.safetensors"
            )
        self._handles: dict[str, object] = {}
        self._path = path

    def _handle(self, filename: str):
        handle = self._handles.get(filename)
        if handle is None:
            handle = safe_open(str(self._path / filename), framework="pt", device="cpu")
            self._handles[filename] = handle
        return handle

    def get(self, key: str) -> torch.Tensor:
        return self._handle(self._map[key]).get_tensor(key)

    def close(self):
        self._handles.clear()


def _keys_of(path: Path) -> list[str]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return list(handle.keys())


def _copy_into(destination: torch.Tensor, source: torch.Tensor):
    """Stage a CPU tensor into a slice of a preallocated GPU buffer."""
    destination.copy_(source, non_blocking=True)


def load_model(path: str | Path, device: torch.device, config: MuseConfig | None = None):
    path = Path(path)
    cfg = config or MuseConfig.from_checkpoint(path)
    shards = _Shards(path)
    started = time.time()

    hidden, inter = cfg.hidden_size, cfg.intermediate_size
    q_dim, kv_dim = cfg.q_dim, cfg.kv_dim
    kw = {"dtype": torch.bfloat16, "device": device}

    embed = torch.empty((cfg.vocab_size, hidden), **kw)
    _copy_into(embed, shards.get("model.language_model.embed_tokens.weight"))
    lm_head = torch.empty((cfg.vocab_size, hidden), **kw)
    _copy_into(lm_head, shards.get("lm_head.weight"))
    final_norm = torch.empty((hidden,), **kw)
    _copy_into(final_norm, shards.get("model.language_model.norm.weight"))

    layers: list[LayerWeights] = []
    for index in range(cfg.num_hidden_layers):
        prefix = f"model.language_model.layers.{index}."
        qkvg = torch.empty((2 * q_dim + 2 * kv_dim, hidden), **kw)
        bounds = [0, q_dim, q_dim + kv_dim, q_dim + 2 * kv_dim, 2 * q_dim + 2 * kv_dim]
        for slot, name in enumerate(("q_proj", "k_proj", "v_proj", "gate_proj")):
            _copy_into(qkvg[bounds[slot]:bounds[slot + 1]],
                       shards.get(f"{prefix}self_attn.{name}.weight"))
        gate_up = torch.empty((2 * inter, hidden), **kw)
        for slot, name in enumerate(("gate_proj", "up_proj")):
            _copy_into(gate_up[slot * inter:(slot + 1) * inter],
                       shards.get(f"{prefix}mlp.{name}.weight"))
        norms = {}
        for name in ("input_layernorm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            buffer = torch.empty((hidden,), **kw)
            _copy_into(buffer, shards.get(f"{prefix}{name}.weight"))
            norms[name] = buffer
        o = torch.empty((hidden, q_dim), **kw)
        _copy_into(o, shards.get(f"{prefix}self_attn.o_proj.weight"))
        down = torch.empty((hidden, inter), **kw)
        _copy_into(down, shards.get(f"{prefix}mlp.down_proj.weight"))
        layers.append(LayerWeights(
            qkvg=qkvg, o=o, gate_up=gate_up, down=down,
            input_norm=norms["input_layernorm"],
            post_attn_norm=norms["post_attention_layernorm"],
            pre_ff_norm=norms["pre_feedforward_layernorm"],
            post_ff_norm=norms["post_feedforward_layernorm"],
        ))
    shards.close()
    torch.cuda.synchronize(device)
    elapsed = time.time() - started
    return cfg, ModelWeights(embed=embed, lm_head=lm_head, final_norm=final_norm,
                             layers=layers), elapsed


@dataclass
class DrafterLayerWeights:
    qkv: torch.Tensor
    o: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor


@dataclass
class DrafterWeights:
    encoder_fc: torch.Tensor
    encoder_norm: torch.Tensor
    final_norm: torch.Tensor
    layers: list[DrafterLayerWeights]


def load_drafter(path: str | Path, device: torch.device, config: DrafterConfig | None = None):
    path = Path(path)
    cfg = config or DrafterConfig.from_checkpoint(path)
    shards = _Shards(path)
    started = time.time()
    hidden, inter = cfg.hidden_size, cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    kw = {"dtype": torch.bfloat16, "device": device}
    available = set(shards._map)

    def pick(*candidates: str) -> str:
        for name in candidates:
            if name in available:
                return name
        raise KeyError(f"none of {candidates} present in the drafter checkpoint")

    encoder_fc = torch.empty((hidden, len(cfg.target_layer_ids) * hidden), **kw)
    _copy_into(encoder_fc, shards.get(pick("model.encoder.fc.weight", "encoder.fc.weight")))
    encoder_norm = torch.empty((hidden,), **kw)
    _copy_into(encoder_norm, shards.get(
        pick("model.encoder.output_norm_enc.weight", "encoder.output_norm_enc.weight")))
    final_norm = torch.empty((hidden,), **kw)
    _copy_into(final_norm, shards.get(pick("model.norm.weight", "norm.weight")))

    layers = []
    for index in range(cfg.num_hidden_layers):
        prefix = pick(f"model.layers.{index}.input_layernorm.weight",
                      f"layers.{index}.input_layernorm.weight")
        prefix = prefix[:prefix.index("input_layernorm")]
        qkv = torch.empty((q_dim + 2 * kv_dim, hidden), **kw)
        bounds = [0, q_dim, q_dim + kv_dim, q_dim + 2 * kv_dim]
        for slot, name in enumerate(("q_proj", "k_proj", "v_proj")):
            _copy_into(qkv[bounds[slot]:bounds[slot + 1]],
                       shards.get(f"{prefix}self_attn.{name}.weight"))
        gate_up = torch.empty((2 * inter, hidden), **kw)
        for slot, name in enumerate(("gate_proj", "up_proj")):
            _copy_into(gate_up[slot * inter:(slot + 1) * inter],
                       shards.get(f"{prefix}mlp.{name}.weight"))
        tensors = {}
        for name in ("input_layernorm", "post_attention_layernorm",
                     "self_attn.q_norm", "self_attn.k_norm"):
            buffer = torch.empty((cfg.head_dim if "q_norm" in name or "k_norm" in name
                                  else hidden,), **kw)
            _copy_into(buffer, shards.get(f"{prefix}{name}.weight"))
            tensors[name] = buffer
        o = torch.empty((hidden, q_dim), **kw)
        _copy_into(o, shards.get(f"{prefix}self_attn.o_proj.weight"))
        down = torch.empty((hidden, inter), **kw)
        _copy_into(down, shards.get(f"{prefix}mlp.down_proj.weight"))
        layers.append(DrafterLayerWeights(
            qkv=qkv, o=o, gate_up=gate_up, down=down,
            input_norm=tensors["input_layernorm"],
            post_attn_norm=tensors["post_attention_layernorm"],
            q_norm=tensors["self_attn.q_norm"], k_norm=tensors["self_attn.k_norm"],
        ))
    shards.close()
    torch.cuda.synchronize(device)
    return cfg, DrafterWeights(encoder_fc=encoder_fc, encoder_norm=encoder_norm,
                               final_norm=final_norm, layers=layers), time.time() - started
