#!/usr/bin/env python3
"""Evaluate one model state on a cached AudioCaps split.

Supports safe resume: completed clip keys are read from the output JSONL and
skipped, and every successful prediction is flushed immediately. Failures are
written to a separate JSONL rather than silently dropped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.model import load_base_model, load_processor

AUDIO_DIR = Path("/mnt/d/audio-llm/datasets/audiocaps_test_audio_16k")
MANIFEST = PROJECT_ROOT / "reports" / "checkpoint_e_eval_manifest.jsonl"


def gib(value: int) -> float:
    return round(value / 1024**3, 4)


def read_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed existing output at {path}:{line_no}: {exc}") from exc
        key = row.get("clip_key")
        if not key:
            raise RuntimeError(f"Existing record missing clip_key at {path}:{line_no}")
        if key in done:
            raise RuntimeError(f"Duplicate clip_key in existing output: {key}")
        done.add(key)
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=["baseline", "step250", "step500", "improved", "full_data"])
    parser.add_argument("--adapter", default=None, help="Required for LoRA conditions")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit")
    parser.add_argument("--config", default=None)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    if args.limit:
        manifest = manifest[: args.limit]
    if args.condition != "baseline" and not args.adapter:
        raise SystemExit("--adapter is required for LoRA conditions")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(args.output)
    manifest_keys = {item["clip_key"] for item in manifest}
    if done == manifest_keys:
        print(f"Already evaluated all {len(done)} clips in {args.output}")
        return 0
    if not done.issubset(manifest_keys):
        raise ValueError(f"Existing output includes clips outside the selected manifest: {args.output}")
    failures_path = args.output.with_suffix(args.output.suffix + ".failures.jsonl")
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")

    processor = load_processor(cfg)  # identical base processor for all states
    t0 = time.perf_counter()
    model = load_base_model(cfg)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model_load_s = time.perf_counter() - t0
    model.eval()
    is_peft = type(model).__name__.startswith("PeftModel") or hasattr(model, "peft_config")
    adapter_loaded = bool(args.adapter) and is_peft

    torch.cuda.synchronize()
    allocated_after_load = gib(torch.cuda.memory_allocated())
    reserved_after_load = gib(torch.cuda.memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    generation = {"max_new_tokens": 100, "do_sample": False, "num_beams": 1}
    started = time.perf_counter()
    evaluated = 0
    failed = 0
    latencies: list[float] = []

    with args.output.open("a", encoding="utf-8") as out:
        for index, item in enumerate(manifest):
            key = item["clip_key"]
            if key in done:
                continue
            audio_path = args.audio_dir / f"{key}.npy"
            if not audio_path.is_file():
                failed += 1
                failure = {"clip_key": key, "error_type": "MissingAudio", "error": str(audio_path)}
                with failures_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(failure) + "\n")
                print(f"FAILED {key}: missing audio", flush=True)
                continue
            audio = np.load(audio_path, mmap_mode="r")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": cfg["dataset"]["instruction"]},
                        {"type": "audio", "audio": np.asarray(audio)},
                    ],
                }
            ]
            try:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                ).to(device=model.device, dtype=model.dtype)
                input_len = inputs["input_ids"].shape[1]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    output_ids = model.generate(**inputs, **generation)
                torch.cuda.synchronize()
                inference_s = time.perf_counter() - t0
                prediction = processor.tokenizer.decode(
                    output_ids[0][input_len:], skip_special_tokens=True
                )
                record = {
                    "clip_key": key,
                    "youtube_id": item["youtube_id"],
                    "start_time": int(item["start_time"]),
                    "audiocap_ids": item["audiocap_ids"],
                    "reference_captions": item["reference_captions"],
                    "reference_count": item["reference_count"],
                    "prediction": prediction,
                    "condition": args.condition,
                    "model_id": cfg["model"]["id"],
                    "model_revision": cfg["model"]["revision"],
                    "adapter": str(args.adapter) if args.adapter else None,
                    "adapter_loaded": adapter_loaded,
                    "adapter_class": type(model).__name__ if adapter_loaded else None,
                    "generation": generation,
                    "inference_seconds": round(inference_s, 4),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                done.add(key)
                evaluated += 1
                latencies.append(inference_s)
                print(json.dumps({k: record[k] for k in ("clip_key", "prediction", "inference_seconds")}, ensure_ascii=False), flush=True)
            except Exception as exc:
                failed += 1
                failure = {"clip_key": key, "error_type": type(exc).__name__, "error": str(exc)}
                with failures_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(failure) + "\n")
                print(f"FAILED {key}: {type(exc).__name__}: {exc}", flush=True)

    total = time.perf_counter() - started
    summary = {
        "condition": args.condition,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_loaded": adapter_loaded,
        "adapter_class": type(model).__name__ if adapter_loaded else None,
        "model_id": cfg["model"]["id"],
        "model_revision": cfg["model"]["revision"],
        "processor_source": cfg["paths"]["model_dir"],
        "manifest_clips": len(manifest),
        "evaluated_this_run": evaluated,
        "skipped_already_done": len(done) - evaluated if done else 0,
        "failed_this_run": failed,
        "completed_total": len(done),
        "model_load_seconds": round(model_load_s, 3),
        "generation": generation,
        "total_inference_seconds": round(total, 3),
        "mean_inference_seconds": round(statistics.mean(latencies), 4) if latencies else None,
        "median_inference_seconds": round(statistics.median(latencies), 4) if latencies else None,
        "gpu_allocated_gib_after_load": allocated_after_load,
        "gpu_reserved_gib_after_load": reserved_after_load,
        "gpu_max_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "gpu_max_reserved_gib": gib(torch.cuda.max_memory_reserved()),
        "errors": failures_path.exists(),
        "output_path": str(args.output),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if failed:
        print(f"WARNING: {failed} failures recorded in {failures_path}", flush=True)
    return 0 if done == manifest_keys else 1


if __name__ == "__main__":
    raise SystemExit(main())
