#!/usr/bin/env python3
"""Verify that the local Audio Flamingo 3 checkpoint is complete and sharded.

Reads only Safetensors headers and the index; it does not load the model weights
into GPU memory. Writes a small JSON record under reports/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from safetensors import safe_open

from src.config import load_config, resolve_path

REQUIRED_FILES = [
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
]


def gib(value: int) -> float:
    return round(value / 1024**3, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    model_dir = Path(cfg["paths"]["model_dir"])

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        print(f"Missing index: {index_path}", file=sys.stderr)
        return 1
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    expected_shards = sorted(set(weight_map.values()))

    files = []
    for name in REQUIRED_FILES + expected_shards:
        path = model_dir / name
        files.append({"path": name, "exists": path.is_file(), "bytes": path.stat().st_size if path.is_file() else None})

    shard_details = []
    tensors_by_shard: dict[str, set[str]] = {}
    for shard in expected_shards:
        path = model_dir / shard
        if not path.is_file():
            shard_details.append({"path": shard, "exists": False})
            continue
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        tensors_by_shard[shard] = keys
        shard_details.append(
            {
                "path": shard,
                "exists": True,
                "bytes": path.stat().st_size,
                "tensor_count": len(keys),
            }
        )

    all_tensor_names = set().union(*tensors_by_shard.values()) if tensors_by_shard else set()
    index_keys = set(weight_map)
    missing_from_disk = sorted(index_keys - all_tensor_names)
    unexpected_on_disk = sorted(all_tensor_names - index_keys)
    wrong_shard = sorted(
        key
        for key, shard in weight_map.items()
        if shard not in tensors_by_shard or key not in tensors_by_shard[shard]
    )

    total_file_bytes = sum(item["bytes"] or 0 for item in files)
    unsharded = model_dir / "model.safetensors"
    report = {
        "model_dir": str(model_dir),
        "index_total_size": index.get("metadata", {}).get("total_size"),
        "index_total_parameters": index.get("metadata", {}).get("total_parameters"),
        "index_tensor_count": len(index_keys),
        "expected_shards": expected_shards,
        "files": files,
        "shards": shard_details,
        "disk_tensor_count": len(all_tensor_names),
        "missing_from_disk": missing_from_disk,
        "unexpected_on_disk": unexpected_on_disk,
        "wrong_shard": wrong_shard,
        "unsharded_model_safetensors_present": unsharded.is_file(),
        "unsharded_model_safetensors_bytes": unsharded.stat().st_size if unsharded.is_file() else None,
        "total_downloaded_bytes": total_file_bytes,
        "total_downloaded_gib": gib(total_file_bytes),
        "complete": (
            all(item["exists"] for item in files)
            and len(tensors_by_shard) == len(expected_shards)
            and not missing_from_disk
            and not wrong_shard
            and not unsharded.is_file()
        ),
    }
    output = resolve_path(cfg, "reports_dir") / "checkpoint_b_model_download.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {output}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
