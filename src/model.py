"""Model and processor loading for the pinned Audio Flamingo 3 checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor


def model_source(cfg: dict[str, Any]) -> tuple[str, str | None]:
    """Prefer the pinned local model directory on D: when it has been downloaded.

    This avoids a second copy in the default Hugging Face cache (on C:) and avoids
    symlink-heavy cache behaviour on the Windows-mounted filesystem.
    """
    local_dir = Path(cfg["paths"]["model_dir"])
    if (local_dir / "config.json").is_file():
        return str(local_dir), None
    return cfg["model"]["id"], cfg["model"]["revision"]


def load_processor(cfg: dict[str, Any]) -> AutoProcessor:
    source, revision = model_source(cfg)
    return AutoProcessor.from_pretrained(source, revision=revision)


def load_processor_from_path(path: str | Path) -> AutoProcessor:
    """Load a processor saved by ``processor.save_pretrained`` (e.g. with an adapter)."""
    return AutoProcessor.from_pretrained(str(path))


def build_lora_config(cfg: dict[str, Any]) -> LoraConfig:
    lora = cfg["lora"]
    return LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["lora_alpha"]),
        target_modules=list(lora["target_modules"]),
        lora_dropout=float(lora["lora_dropout"]),
        bias=str(lora["bias"]),
        task_type=str(lora["task_type"]),
    )


def load_base_model(cfg: dict[str, Any]) -> AudioFlamingo3ForConditionalGeneration:
    """Load the official checkpoint in BF16 with device_map='auto' as in the tutorial."""
    source, revision = model_source(cfg)
    return AudioFlamingo3ForConditionalGeneration.from_pretrained(
        source,
        revision=revision,
        torch_dtype=torch.bfloat16,
        device_map=cfg["model"]["device_map"],
    )


def load_training_model(cfg: dict[str, Any]) -> Any:
    model = load_base_model(cfg)
    model = get_peft_model(model, build_lora_config(cfg))
    model.print_trainable_parameters()
    return model


def load_adapter_model(cfg: dict[str, Any], adapter_dir: str | Path) -> Any:
    """Load the frozen base checkpoint and attach a saved LoRA adapter."""
    base_model = load_base_model(cfg)
    return PeftModel.from_pretrained(base_model, str(adapter_dir))
