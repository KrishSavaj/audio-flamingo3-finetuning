"""Baseline and LoRA-adapter caption generation for the fixed evaluation subset.

Inference follows the tutorial: instruction "Describe the audio.", the official
processor chat template, add_generation_prompt=True, and max_new_tokens=100.
Greedy decoding is made explicit for reproducibility.

This script saves predictions, references, timings, and a summary JSON. Caption
metrics (CIDEr etc.) are deliberately not computed until a verified metric
implementation is approved.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from transformers import __version__ as transformers_version

from .config import load_config, resolve_path
from .data import audio_to_mono_numpy, build_streaming_dataset, build_streaming_datasets, cast_audio_16khz
from .model import load_adapter_model, load_base_model, load_processor, load_processor_from_path

try:
    import psutil
except Exception:  # pragma: no cover - psutil is present in the validated env
    psutil = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to tutorial_config.yaml")
    parser.add_argument("--adapter", default=None, help="Saved LoRA adapter directory (omit for baseline)")
    parser.add_argument("--split", choices=["eval", "test"], default="eval")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for smoke tests")
    parser.add_argument("--output", default=None, help="JSONL output path")
    return parser.parse_args()


def build_eval_dataset(cfg: dict[str, Any], split: str):
    if split == "eval":
        _, eval_dataset = build_streaming_datasets(cfg)
        return eval_dataset

    dataset = cast_audio_16khz(
        build_streaming_dataset(cfg, split=cfg["dataset"]["test_split"]),
        int(cfg["dataset"]["sampling_rate"]),
    )
    return dataset.take(int(cfg["dataset"]["eval_examples"]))


def load_manifest_ids(cfg: dict[str, Any]) -> dict[int, int]:
    path = resolve_path(cfg, "reports_dir") / "eval_manifest.jsonl"
    if not path.exists():
        return {}
    ids: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            ids[int(record["index"])] = int(record["audiocap_id"])
    return ids


def gib(value: int) -> float:
    return round(value / 1024**3, 4)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    adapter_processor_dir = Path(args.adapter) if args.adapter else None
    use_saved_processor = bool(
        adapter_processor_dir
        and (adapter_processor_dir / "processor_config.json").is_file()
    )
    t0 = time.perf_counter()
    processor = (
        load_processor_from_path(adapter_processor_dir)
        if use_saved_processor
        else load_processor(cfg)
    )
    processor_load_s = time.perf_counter() - t0
    processor_source = str(adapter_processor_dir) if use_saved_processor else str(cfg["paths"]["model_dir"])

    t0 = time.perf_counter()
    if args.adapter:
        model = load_adapter_model(cfg, args.adapter)
        condition = "lora"
    else:
        model = load_base_model(cfg)
        condition = "baseline"
    model_load_s = time.perf_counter() - t0
    model.eval()
    is_peft_model = type(model).__name__.startswith("PeftModel") or hasattr(model, "peft_config")
    adapter_loaded = bool(args.adapter) and is_peft_model

    parameter_count = sum(param.numel() for param in model.parameters())
    dtype = str(next(model.parameters()).dtype)
    hf_device_map = getattr(model, "hf_device_map", None)
    param_devices: dict[str, int] = {}
    for param in model.parameters():
        key = str(param.device)
        param_devices[key] = param_devices.get(key, 0) + param.numel()

    torch.cuda.synchronize()
    allocated_after_load = gib(torch.cuda.memory_allocated())
    reserved_after_load = gib(torch.cuda.memory_reserved())
    cpu_rss_after_load = gib(psutil.Process().memory_info().rss) if psutil else None

    print(f"condition: {condition}")
    print(f"model class: {type(model).__name__}")
    print(f"adapter requested: {bool(args.adapter)}; adapter loaded: {adapter_loaded}")
    print(f"parameter count: {parameter_count:,}")
    print(f"dtype: {dtype}")
    print(f"hf_device_map: {hf_device_map}")
    print(f"parameter devices: {param_devices}")
    print(f"processor load: {processor_load_s:.2f} s")
    print(f"model load: {model_load_s:.2f} s")
    print(f"CUDA allocated/reserved after load: {allocated_after_load} / {reserved_after_load} GiB")
    print(f"CPU RSS after load: {cpu_rss_after_load} GiB")

    dataset = build_eval_dataset(cfg, args.split)
    default_limit = int(cfg["dataset"]["eval_examples"])
    limit = args.limit if args.limit is not None else default_limit
    manifest_ids = load_manifest_ids(cfg) if args.split == "eval" else {}

    output_path = (
        Path(args.output)
        if args.output
        else resolve_path(cfg, "output_dir") / f"{condition}_{args.split}_predictions.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    generation = {
        "max_new_tokens": int(cfg["evaluation"]["max_new_tokens"]),
        "do_sample": bool(cfg["evaluation"]["do_sample"]),
        "num_beams": int(cfg["evaluation"]["num_beams"]),
    }

    train_examples = int(cfg["dataset"]["train_examples"])
    records = []
    latencies = []
    total_start = time.perf_counter()

    for local_index, sample in enumerate(dataset):
        if local_index >= limit:
            break
        # The evaluation subset is the global stream positions 1000..1099.
        index = train_examples + local_index if args.split == "eval" else local_index
        if index in manifest_ids and manifest_ids[index] != int(sample["audiocap_id"]):
            raise RuntimeError(
                f"Evaluation order mismatch at index {index}: "
                f"manifest={manifest_ids[index]} stream={sample['audiocap_id']}"
            )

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

        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **generation)
        torch.cuda.synchronize()
        inference_s = time.perf_counter() - start
        latencies.append(inference_s)

        prediction = processor.tokenizer.decode(
            output_ids[0][input_len:], skip_special_tokens=True
        )

        record = {
            "index": index,
            "split": args.split,
            "audiocap_id": int(sample["audiocap_id"]),
            "youtube_id": sample["youtube_id"],
            "start_time": int(sample["start_time"]),
            "reference_caption": sample["caption"],
            "prediction": prediction,
            "model_id": cfg["model"]["id"],
            "model_revision": cfg["model"]["revision"],
            "adapter": str(args.adapter) if args.adapter else None,
            "generation": generation,
            "inference_seconds": round(inference_s, 4),
        }
        records.append(record)
        print(
            json.dumps(
                {k: record[k] for k in ("index", "audiocap_id", "inference_seconds", "prediction")},
                ensure_ascii=False,
            )
        )

    total_s = time.perf_counter() - total_start
    if len(records) != limit:
        raise RuntimeError(f"Expected {limit} predictions, produced {len(records)}")

    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "condition": condition,
        "split": args.split,
        "prediction_count": len(records),
        "model_id": cfg["model"]["id"],
        "model_revision": cfg["model"]["revision"],
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_loaded": adapter_loaded,
        "adapter_class": type(model).__name__ if adapter_loaded else None,
        "processor_source": processor_source,
        "model_class": type(model).__name__,
        "parameter_count": parameter_count,
        "dtype": dtype,
        "hf_device_map": hf_device_map,
        "parameter_devices": param_devices,
        "processor_load_seconds": round(processor_load_s, 3),
        "model_load_seconds": round(model_load_s, 3),
        "gpu_allocated_gib_after_load": allocated_after_load,
        "gpu_reserved_gib_after_load": reserved_after_load,
        "gpu_max_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "gpu_max_reserved_gib": gib(torch.cuda.max_memory_reserved()),
        "cpu_rss_gib_after_load": cpu_rss_after_load,
        "total_inference_seconds": round(total_s, 3),
        "mean_inference_seconds": round(statistics.mean(latencies), 4) if latencies else None,
        "median_inference_seconds": round(statistics.median(latencies), 4) if latencies else None,
        "generation": generation,
        "torch_version": torch.__version__,
        "transformers_version": transformers_version,
        "cuda_version": torch.version.cuda,
        "output_path": str(output_path),
    }
    summary_path = output_path.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Wrote {len(records)} predictions to {output_path}")
    print(f"Wrote summary to {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
