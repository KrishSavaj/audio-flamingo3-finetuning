"""Generate one caption from a local file or a configured validation example."""

from __future__ import annotations

import argparse
import numpy as np
import torch
import torchaudio

from .config import load_config
from .data import audio_to_mono_numpy, build_full_datasets
from .evaluate import build_eval_dataset
from .model import load_adapter_model, load_base_model, load_processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to tutorial_config.yaml")
    parser.add_argument("--audio", default=None, help="Path to an audio file; if omitted, use the first eval sample")
    parser.add_argument("--adapter", default=None, help="Saved LoRA adapter directory (omit for baseline)")
    return parser.parse_args()


def load_local_audio(path: str, target_sr: int) -> np.ndarray:
    waveform, sample_rate = torchaudio.load(path)
    if sample_rate != target_sr:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sr)
    return waveform[0].detach().cpu().numpy()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    processor = load_processor(cfg)
    model = load_adapter_model(cfg, args.adapter) if args.adapter else load_base_model(cfg)

    model.eval()

    if args.audio:
        audio_array = load_local_audio(args.audio, int(cfg["dataset"]["sampling_rate"]))
    else:
        if "validation_split" in cfg["dataset"]:
            dataset, = build_full_datasets(cfg, cfg["dataset"]["validation_split"])
        else:
            dataset = build_eval_dataset(cfg, "eval")
        sample = next(iter(dataset))
        audio_array = audio_to_mono_numpy(sample["audio"])

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": cfg["dataset"]["instruction"]},
                {"type": "audio", "audio": audio_array},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    ).to(device=model.device, dtype=model.dtype)
    input_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=int(cfg["evaluation"]["max_new_tokens"]),
        )
    print(processor.tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
