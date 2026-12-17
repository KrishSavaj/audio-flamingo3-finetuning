#!/usr/bin/env python3
"""Read-only environment check for the Audio Flamingo 3 replication."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import accelerate
import datasets
import numpy as np
import peft
import torch
import torchaudio
import torchcodec
import transformers

from src.config import load_config


def gib(value: int) -> float:
    return value / 1024**3


def main() -> int:
    cfg = load_config()
    print(f"Python          : {sys.version.split()[0]}")
    print(f"torch           : {torch.__version__}")
    print(f"torchaudio      : {torchaudio.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"transformers    : {transformers.__version__}")
    print(f"peft            : {peft.__version__}")
    print(f"accelerate      : {accelerate.__version__}")
    print(f"datasets        : {datasets.__version__}")
    print(f"torchcodec      : {torchcodec.__version__}")
    print(f"numpy           : {np.__version__}")

    cuda_ok = torch.cuda.is_available()
    print(f"cuda.is_available: {cuda_ok}")
    if cuda_ok:
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        print(f"GPU             : {torch.cuda.get_device_name(index)}")
        print(f"compute capability: {props.major}.{props.minor}")
        print(f"VRAM total/free : {gib(total):.2f} / {gib(free):.2f} GiB")

    free_c = shutil.disk_usage("/mnt/c").free
    free_d = shutil.disk_usage("/mnt/d").free
    print(f"C: free         : {gib(free_c):.2f} GiB")
    print(f"D: free         : {gib(free_d):.2f} GiB")
    print(f"model revision  : {cfg['model']['revision']}")
    print(f"dataset revision: {cfg['dataset']['revision']}")

    from transformers import AudioFlamingo3ForConditionalGeneration  # noqa: F401

    print("AudioFlamingo3 class: OK")

    ok = cuda_ok and free_c >= 50 * 1024**3
    if not ok:
        print("ENVIRONMENT CHECK FAILED (CUDA unavailable or C: below 50 GiB)", file=sys.stderr)
        return 1
    print("ENVIRONMENT CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
