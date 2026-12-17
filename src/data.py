"""AudioCaps streaming dataset construction, exactly as in the tutorial.

Reference:
https://huggingface.co/docs/transformers/main/en/tasks/audio_text_to_text

The tutorial split is order-based, not random:
    train = first 1,000 streamed examples
    eval  = next 100 streamed examples
No shuffle is applied.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from datasets import Audio, Dataset, IterableDataset, load_dataset

from .config import resolve_path


def build_streaming_dataset(cfg: dict[str, Any], split: str | None = None) -> IterableDataset:
    """Load the pinned AudioCaps split in streaming mode (no shuffle)."""
    dataset_cfg = cfg["dataset"]
    return load_dataset(
        dataset_cfg["id"],
        split=split or dataset_cfg["split"],
        streaming=True,
        revision=dataset_cfg["revision"],
    )


def cast_audio_16khz(dataset: IterableDataset, sampling_rate: int) -> IterableDataset:
    """Cast the audio column to 16 kHz, as required by the Whisper feature extractor."""
    return dataset.cast_column("audio", Audio(sampling_rate=sampling_rate))


def build_streaming_datasets(cfg: dict[str, Any]) -> tuple[IterableDataset, IterableDataset]:
    """Return the exact tutorial train/eval streaming subsets."""
    dataset_cfg = cfg["dataset"]
    dataset = build_streaming_dataset(cfg)
    dataset = cast_audio_16khz(dataset, int(dataset_cfg["sampling_rate"]))
    train_dataset = dataset.take(int(dataset_cfg["train_examples"]))
    eval_dataset = dataset.skip(int(dataset_cfg["train_examples"])).take(
        int(dataset_cfg["eval_examples"])
    )
    return train_dataset, eval_dataset


def build_full_datasets(cfg: dict[str, Any], *splits: str) -> list[Dataset]:
    """Load sized, disk-backed splits so Trainer can complete a full epoch."""
    dataset_cfg = cfg["dataset"]
    datasets = load_dataset(
        dataset_cfg["id"],
        revision=dataset_cfg["revision"],
        split=list(splits),
        cache_dir=str(resolve_path(cfg, "cache_dir") / "datasets"),
        streaming=False,
        keep_in_memory=False,
    )
    for split, dataset in zip(splits, datasets, strict=True):
        expected = dataset_cfg["expected_rows"][split]
        if len(dataset) != expected:
            raise ValueError(f"{split}: expected {expected:,} rows, found {len(dataset):,}")
        print(f"AudioCaps {split}: {len(dataset):,} rows", flush=True)
    return [
        dataset.cast_column("audio", Audio(sampling_rate=int(dataset_cfg["sampling_rate"])))
        for dataset in datasets
    ]


def audio_to_mono_numpy(audio: Any) -> np.ndarray:
    """Extract the first channel as a NumPy array.

    This mirrors the tutorial's collator expression:
        feature["audio"].get_all_samples().data[0].numpy()
    with a CPU transfer added so it also works if a decoder returns a CUDA tensor.
    """
    if hasattr(audio, "get_all_samples"):
        samples = audio.get_all_samples()
        first_channel = samples.data[0]
        if hasattr(first_channel, "detach"):
            first_channel = first_channel.detach().cpu()
        return np.asarray(first_channel.numpy() if hasattr(first_channel, "numpy") else first_channel)

    # Fallback for non-torchcodec Audio representations.
    if isinstance(audio, dict) and "array" in audio:
        array = np.asarray(audio["array"])
        return array[0] if array.ndim > 1 else array

    raise TypeError(f"Unsupported audio object of type {type(audio)!r}")
