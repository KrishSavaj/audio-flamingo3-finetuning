#!/usr/bin/env python3
"""Verify the exact AudioCaps streaming split and save a reproducibility manifest.

This script does not save audio. It streams ``train_examples + eval_examples``
records, decodes each one at 16 kHz, records identifiers/captions/durations, and
writes JSONL manifests plus a summary fingerprint under reports/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path  # noqa: E402  (must precede datasets import)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to tutorial_config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for a smoke test")
    parser.add_argument("--recheck-first", type=int, default=3, help="Re-open the stream and verify this many IDs")
    return parser.parse_args()


def canonical_record(record: dict) -> dict:
    return {
        "index": record.get("index"),
        "split": record.get("split"),
        "audiocap_id": record.get("audiocap_id"),
        "youtube_id": record.get("youtube_id"),
        "start_time": record.get("start_time"),
        "caption": record.get("caption"),
        "audio_length": record.get("audio_length"),
    }


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    cache_dir = resolve_path(cfg, "cache_dir") / "datasets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keep the dataset cache on D:; do not override HF_HOME so the existing
    # Hugging Face token remains discoverable for authenticated rate limits.
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir))

    import datasets
    import numpy as np
    import torchcodec

    from src.data import build_streaming_dataset, cast_audio_16khz

    try:
        from huggingface_hub import get_token

        hub_authenticated = get_token() is not None
    except Exception:
        hub_authenticated = False

    train_examples = int(cfg["dataset"]["train_examples"])
    eval_examples = int(cfg["dataset"]["eval_examples"])
    total = train_examples + eval_examples
    if args.limit is not None:
        total = min(total, args.limit)

    dataset = build_streaming_dataset(cfg)
    dataset = cast_audio_16khz(dataset, int(cfg["dataset"]["sampling_rate"]))
    iterator = iter(dataset)

    records: list[dict] = []
    errors: list[dict] = []
    start = time.time()

    for index in range(total):
        try:
            sample = next(iterator)
            audio = sample["audio"]
            samples = audio.get_all_samples()
            sample_rate = int(samples.sample_rate)
            data = samples.data
            num_channels = int(data.shape[0])
            num_samples = int(data.shape[-1])
            duration_s = num_samples / sample_rate
            first_channel = data[0].detach().cpu().numpy()
            finite = bool(np.isfinite(first_channel).all())

            record = {
                "index": index,
                "split": "train" if index < train_examples else "eval",
                "audiocap_id": int(sample["audiocap_id"]),
                "youtube_id": sample["youtube_id"],
                "start_time": int(sample["start_time"]),
                "caption": sample["caption"],
                "audio_length": int(sample["audio_length"]),
                "audio_decoded": True,
                "sample_rate": sample_rate,
                "num_channels": num_channels,
                "num_samples": num_samples,
                "duration_s": round(duration_s, 6),
                "dtype": str(first_channel.dtype),
                "finite": finite,
                "min": float(first_channel.min()),
                "max": float(first_channel.max()),
            }
            records.append(record)
        except Exception as exc:  # keep going to characterise the full split
            error = {"index": index, "error_type": type(exc).__name__, "error": str(exc)}
            errors.append(error)
            records.append({"index": index, "split": "train" if index < train_examples else "eval", **error})

        if (index + 1) % 100 == 0 or index + 1 == total:
            print(f"processed {index + 1}/{total} (errors={len(errors)})", flush=True)

    elapsed = time.time() - start
    decoded = [r for r in records if r.get("audio_decoded")]
    train_records = [r for r in records if r["split"] == "train" and r.get("audio_decoded")]
    eval_records = [r for r in records if r["split"] == "eval" and r.get("audio_decoded")]

    fingerprint = hashlib.sha256(
        json.dumps([canonical_record(r) for r in records], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    # Re-open the stream from the beginning and verify a few IDs independently.
    recheck = {"checked": 0, "match": None, "observed": []}
    if args.recheck_first > 0 and total >= args.recheck_first:
        second = cast_audio_16khz(
            build_streaming_dataset(cfg), int(cfg["dataset"]["sampling_rate"])
        )
        second_iter = iter(second)
        observed = [int(next(second_iter)["audiocap_id"]) for _ in range(args.recheck_first)]
        expected = [int(records[i]["audiocap_id"]) for i in range(args.recheck_first)]
        recheck = {"checked": args.recheck_first, "match": observed == expected, "observed": observed}

    durations = [r["duration_s"] for r in decoded]
    summary = {
        "dataset_id": cfg["dataset"]["id"],
        "dataset_revision": cfg["dataset"]["revision"],
        "datasets_version": datasets.__version__,
        "torchcodec_version": torchcodec.__version__,
        "requested_total": total,
        "decoded_total": len(decoded),
        "error_count": len(errors),
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "sampling_rates_observed": sorted({r["sample_rate"] for r in decoded}),
        "all_sampling_rate_16000": all(r["sample_rate"] == 16000 for r in decoded),
        "all_finite": all(r["finite"] for r in decoded),
        "durations_s": {
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
            "mean": round(sum(durations) / len(durations), 6) if durations else None,
        },
        "first_train": canonical_record(train_records[0]) if train_records else None,
        "first_eval": canonical_record(eval_records[0]) if eval_records else None,
        "last_eval": canonical_record(eval_records[-1]) if eval_records else None,
        "fingerprint_sha256": fingerprint,
        "order_recheck": recheck,
        "hub_authenticated": hub_authenticated,
        "hf_datasets_cache": os.environ.get("HF_DATASETS_CACHE"),
        "elapsed_s": round(elapsed, 2),
        "errors": errors,
    }

    reports_dir = resolve_path(cfg, "reports_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = reports_dir / "dataset_manifest.jsonl"
    eval_path = reports_dir / "eval_manifest.jsonl"
    summary_path = reports_dir / "dataset_verification.json"

    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as handle:
        for record in eval_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    ok = (
        len(errors) == 0
        and len(train_records) == min(train_examples, total)
        and len(eval_records) == max(0, total - train_examples)
        and summary["all_sampling_rate_16000"]
        and summary["all_finite"]
        and recheck["match"] in (True, None)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
