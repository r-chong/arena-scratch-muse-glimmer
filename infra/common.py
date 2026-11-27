"""Shared Modal image / volume definitions for the muse-glimmer scratch arm."""

import modal

CHECKPOINT_REPO = "meta-models/Muse-Glimmer-30B"
CHECKPOINT_REVISION = "cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER_REPO = "meta-models/Muse-Glimmer-30B-assistant"
DRAFTER_REVISION = "c676cce91658f9568aaf264a416211e2782735b7"

VOLUME_NAME = "muse-weights"
WEIGHTS_ROOT = "/weights"

# Versions pinned by /shared/bench/common-stack.lock.
PINS = [
    "torch==2.15.0",
    "safetensors==0.8.0",
    "numpy==2.3.4",
    "tokenizers==0.23.1",
    "transformers==5.19.0",
    "flashinfer-python==0.7.1",
    "aiohttp==3.14.5",
    "huggingface-hub==1.33.0",
    "hf-xet==1.8.0",
    "einops==0.8.2",
    "triton==3.9.0",
    "nvidia-ml-py==13.615.71",
]

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==1.33.0", "hf-xet==1.8.0", "tqdm==4.70.1")
)
