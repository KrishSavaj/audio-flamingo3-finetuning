"""Select a saved adapter on the official AudioCaps validation split."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from analyze_test_results import PTBTokenizer, load_predictions, score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data import audio_to_mono_numpy, build_full_datasets


def cache_validation(cfg: dict, manifest_path: Path, audio_dir: Path) -> dict[str, dict]:
    if manifest_path.is_file():
        return {row["clip_key"]: row for row in map(json.loads, manifest_path.read_text().splitlines())}

    validation, = build_full_datasets(cfg, cfg["dataset"]["validation_split"])
    audio_dir.mkdir(parents=True, exist_ok=True)
    clips: dict[str, dict] = {}
    for row in validation:
        youtube_id = row["youtube_id"]
        start = int(row["start_time"])
        key = f"{youtube_id}_{start}"
        clip = clips.setdefault(key, {
            "clip_key": key, "youtube_id": youtube_id, "start_time": start,
            "audiocap_ids": [], "reference_captions": [],
        })
        clip["audiocap_ids"].append(int(row["audiocap_id"]))
        clip["reference_captions"].append(row["caption"])
        path = audio_dir / f"{key}.npy"
        if not path.is_file():
            array = audio_to_mono_numpy(row["audio"]).astype(np.float32, copy=False)
            if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
                raise ValueError(f"Invalid validation waveform for {key}")
            staging = path.with_suffix(".tmp.npy")
            np.save(staging, array, allow_pickle=False)
            staging.replace(path)

    for clip in clips.values():
        clip["reference_count"] = len(clip["reference_captions"])
    staging = manifest_path.with_suffix(".tmp")
    staging.write_text("".join(json.dumps(clip) + "\n" for clip in clips.values()), encoding="utf-8")
    staging.replace(manifest_path)
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    directory = resolve_path(cfg, "output_dir") / "validation"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.jsonl"
    audio_dir = directory / "audio"
    clips = cache_validation(cfg, manifest_path, audio_dir)
    keys = list(clips)
    tokenizer = PTBTokenizer()
    references = tokenizer.tokenize({
        key: [{"caption": text} for text in clip["reference_captions"]] for key, clip in clips.items()
    })

    checkpoint_dir = resolve_path(cfg, "checkpoint_dir")
    checkpoints = sorted(checkpoint_dir.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    if not checkpoints:
        raise RuntimeError(f"No saved training checkpoints found in {checkpoint_dir}")
    results = []
    for checkpoint in checkpoints:
        if not (checkpoint / "adapter_model.safetensors").is_file():
            raise RuntimeError(f"Missing adapter weights in {checkpoint}")
        output = directory / f"{checkpoint.name}.jsonl"
        subprocess.run([
            sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate_test_set.py"),
            "--config", str(args.config), "--condition", "full_data", "--adapter", str(checkpoint),
            "--manifest", str(manifest_path), "--audio-dir", str(audio_dir), "--output", str(output),
        ], check=True)
        predictions = load_predictions(output, clips, allow_empty=True)
        if predictions.keys() != clips.keys():
            raise ValueError(f"Incomplete validation predictions in {output}")
        hypotheses = tokenizer.tokenize({
            key: [{"caption": predictions[key]["prediction"]}] for key in keys
        })
        metrics = score(references, hypotheses, keys)
        results.append({
            "checkpoint": str(checkpoint),
            "cider": metrics["cider"], "rouge_l": metrics["rouge_l"], "bleu_4": metrics["bleu_4"],
        })

    # Checkpoints are in ascending step order, so exact ties favor the earlier one.
    selected = max(results, key=lambda result: result["cider"])
    report = {"split": "validation", "clips": len(keys), "selected": selected, "checkpoints": results}
    report_path = resolve_path(cfg, "reports_dir") / "validation_selection.json"
    staging = report_path.with_suffix(".tmp")
    staging.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    staging.replace(report_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
