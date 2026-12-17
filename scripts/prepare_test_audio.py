#!/usr/bin/env python3
"""Cache AudioCaps test audio at 16 kHz once for reproducible three-state evaluation.

Reads the pinned OpenSound/AudioCaps test split and saves one mono float32 array
per unique (youtube_id, start_time) clip. Uses the official-reference evaluation
manifest to define the 883 available clips. Resumable: existing .npy files are
skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import Audio, load_dataset

from src.config import load_config, resolve_path
from src.data import audio_to_mono_numpy

CACHE_DIR = Path("/mnt/d/audio-llm/datasets/audiocaps_test_audio_16k")
REPORTS = PROJECT_ROOT / "reports"


def clip_key(youtube_id: str, start_time: int) -> str:
    return f"{youtube_id}_{int(start_time)}"


def safe_name(key: str) -> str:
    return key.replace("/", "_") + ".npy"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test this many expected clips")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = [json.loads(line) for line in (REPORTS / "checkpoint_e_eval_manifest.jsonl").read_text().splitlines()]
    if args.limit:
        manifest = manifest[: args.limit]
    expected = {row["clip_key"]: row for row in manifest}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cached = {row["clip_key"] for row in manifest if (CACHE_DIR / safe_name(row["clip_key"])).is_file()}
    missing = set(expected) - cached
    print(f"expected clips: {len(expected)}; already cached: {len(cached)}; missing: {len(missing)}", flush=True)

    metadata: dict[str, dict] = {}
    failures: list[dict] = []

    if missing:
        dataset = load_dataset(cfg["dataset"]["id"], split="test", streaming=True, revision=cfg["dataset"]["revision"])
        dataset = dataset.cast_column("audio", Audio(sampling_rate=int(cfg["dataset"]["sampling_rate"])))
        dataset = dataset.select_columns(["youtube_id", "start_time", "audio"])

        start = time.time()
        rows = 0
        for sample in dataset:
            rows += 1
            key = clip_key(sample["youtube_id"], sample["start_time"])
            if key not in missing:
                if rows % 250 == 0:
                    print(f"rows scanned: {rows}; cached: {len(metadata) + len(cached)}; remaining: {len(missing)}", flush=True)
                continue
            try:
                samples = sample["audio"].get_all_samples()
                sr = int(samples.sample_rate)
                arr = audio_to_mono_numpy(sample["audio"])
                if sr != 16000:
                    raise ValueError(f"decoded sample rate {sr}, expected 16000")
                if arr.ndim != 1 or arr.size == 0:
                    raise ValueError(f"unexpected audio shape {arr.shape}")
                if not np.isfinite(arr).all():
                    raise ValueError("non-finite audio values")
                tmp = CACHE_DIR / (safe_name(key) + ".tmp.npy")
                np.save(tmp, arr.astype(np.float32))
                os.replace(tmp, CACHE_DIR / safe_name(key))
                metadata[key] = {
                    "clip_key": key,
                    "sample_rate": sr,
                    "num_samples": int(arr.size),
                    "duration_s": round(float(arr.size) / sr, 6),
                    "dtype": str(arr.dtype),
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "finite": True,
                }
                missing.remove(key)
                if len(metadata) % 50 == 0:
                    print(f"decoded {len(metadata)} new clips; remaining {len(missing)}; elapsed {round(time.time()-start,1)}s", flush=True)
                if not missing:
                    break
            except Exception as exc:
                failures.append({"clip_key": key, "error_type": type(exc).__name__, "error": str(exc)})
                print(f"FAILED {key}: {type(exc).__name__}: {exc}", flush=True)

        print(f"scan finished: rows={rows}, new={len(metadata)}, failures={len(failures)}, remaining={len(missing)}, elapsed={round(time.time()-start,1)}s", flush=True)

    cached_after = {row["clip_key"] for row in manifest if (CACHE_DIR / safe_name(row["clip_key"])).is_file()}
    missing_after = sorted(set(expected) - cached_after)
    # Metadata for already-cached clips is reconstructed from arrays.
    all_meta = []
    for row in manifest:
        key = row["clip_key"]
        path = CACHE_DIR / safe_name(key)
        if not path.is_file():
            continue
        arr = np.load(path, mmap_mode="r")
        all_meta.append({
            "clip_key": key,
            "sample_rate": 16000,
            "num_samples": int(arr.size),
            "duration_s": round(float(arr.size) / 16000, 6),
            "dtype": str(arr.dtype),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "finite": bool(np.isfinite(arr).all()),
        })

    summary = {
        "dataset_id": cfg["dataset"]["id"],
        "dataset_revision": cfg["dataset"]["revision"],
        "split": "test",
        "expected_clips": len(expected),
        "cached_clips": len(cached_after),
        "missing_clips": missing_after,
        "failure_count": len(failures),
        "failures": failures,
        "cache_dir": str(CACHE_DIR),
        "cache_bytes": sum((CACHE_DIR / safe_name(k)).stat().st_size for k in cached_after),
        "sampling_rates_observed": sorted({m["sample_rate"] for m in all_meta}),
        "all_finite": all(m["finite"] for m in all_meta),
        "duration_s": {
            "min": min((m["duration_s"] for m in all_meta), default=None),
            "max": max((m["duration_s"] for m in all_meta), default=None),
            "mean": round(float(np.mean([m["duration_s"] for m in all_meta])), 6) if all_meta else None,
        },
    }
    (REPORTS / "checkpoint_e_audio_cache_metadata.jsonl").write_text(
        "\n".join(json.dumps(m) for m in all_meta) + "\n", encoding="utf-8"
    )
    (REPORTS / "checkpoint_e_audio_cache_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)[:4000], flush=True)
    return 0 if not missing_after else 1


if __name__ == "__main__":
    raise SystemExit(main())
