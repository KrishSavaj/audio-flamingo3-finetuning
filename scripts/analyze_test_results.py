#!/usr/bin/env python3
"""Compute AudioCaps test-subset metrics and tutorial qualitative examples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from importlib.metadata import version
from pathlib import Path

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def load_predictions(path: Path, manifest: dict[str, dict], *, allow_empty: bool = False) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records: dict[str, dict] = {}
    for row in rows:
        key = row["clip_key"]
        if key in records:
            raise ValueError(f"Duplicate clip_key in {path}: {key}")
        if key not in manifest:
            raise ValueError(f"Unknown clip_key in {path}: {key}")
        if row["reference_captions"] != manifest[key]["reference_captions"]:
            raise ValueError(f"Reference mismatch for {key} in {path}")
        if not allow_empty and not row["prediction"].strip():
            raise ValueError(f"Empty prediction for {key} in {path}")
        records[key] = row
    return records


def score(gts_tok, res_tok, keys):
    gts = {i: gts_tok[key] for i, key in enumerate(keys)}
    res = {i: [res_tok[key][0]] for i, key in enumerate(keys)}
    cider_score, cider_per = Cider().compute_score(gts, res)
    rouge_score, rouge_per = Rouge().compute_score(gts, res)
    bleu_score, _ = Bleu(4).compute_score(gts, res)
    return {
        "cider": float(cider_score),
        "rouge_l": float(rouge_score),
        "bleu_1": float(bleu_score[0]),
        "bleu_2": float(bleu_score[1]),
        "bleu_3": float(bleu_score[2]),
        "bleu_4": float(bleu_score[3]),
        "cider_per_example": {key: float(cider_per[i]) for i, key in enumerate(keys)},
        "rouge_per_example": {key: float(rouge_per[i]) for i, key in enumerate(keys)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--step250", required=True, type=Path)
    parser.add_argument("--step500", required=True, type=Path)
    parser.add_argument("--improved", type=Path, help="Optional assistant-only adapter predictions")
    parser.add_argument("--full-data", type=Path, help="Optional full-training-split adapter predictions")
    parser.add_argument("--manifest", default=PROJECT_ROOT / "reports" / "checkpoint_e_eval_manifest.jsonl", type=Path)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--qualitative-output", type=Path, required=True)
    args = parser.parse_args()

    manifest_rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    manifest = {row["clip_key"]: row for row in manifest_rows}
    keys = [row["clip_key"] for row in manifest_rows]
    predictions = {
        "baseline": load_predictions(args.baseline, manifest),
        "step250": load_predictions(args.step250, manifest),
        "step500": load_predictions(args.step500, manifest),
    }
    if args.improved is not None:
        predictions["improved"] = load_predictions(args.improved, manifest)
    if args.full_data is not None:
        predictions["full_data"] = load_predictions(args.full_data, manifest, allow_empty=True)
    for name, rows in predictions.items():
        missing = set(keys) - set(rows)
        extra = set(rows) - set(keys)
        if missing or extra:
            raise ValueError(f"{name}: completed={len(rows)}/{len(keys)} missing={len(missing)} extra={len(extra)}")

    tokenizer = PTBTokenizer()
    gts_raw = {key: [{"caption": caption} for caption in manifest[key]["reference_captions"]] for key in keys}
    gts_tok = tokenizer.tokenize(gts_raw)
    res_tok = {
        name: tokenizer.tokenize({key: [{"caption": predictions[name][key]["prediction"]}] for key in keys})
        for name in predictions
    }
    results = {name: score(gts_tok, res_tok[name], keys) for name in predictions}

    comparison = {}
    lora_conditions = [name for name in predictions if name != "baseline"]
    for name in lora_conditions:
        comparison[name] = {}
        for metric in ("cider", "rouge_l", "bleu_1", "bleu_2", "bleu_3", "bleu_4"):
            base_value = results["baseline"][metric]
            value = results[name][metric]
            comparison[name][metric] = {
                "value": value,
                "absolute_difference_from_baseline": value - base_value,
                "percent_difference_from_baseline": (value - base_value) / abs(base_value) * 100,
            }

    report = {
        "evaluation": {
            "dataset": "OpenSound/AudioCaps (test split, pinned revision)",
            "available_clips": len(keys),
            "official_clips": 975,
            "coverage": round(len(keys) / 975, 4),
            "references_per_clip": 5,
            "reference_source": "Official AudioCaps test.csv matched to OpenSound audio; one retained clip has 5 official rows including one duplicate caption.",
            "prompt": "Describe the audio.",
            "generation": "greedy, max_new_tokens=100; tutorial-matched, not paper-verified",
            "metric_implementation": f"pycocoevalcap=={version('pycocoevalcap')}, pycocotools=={version('pycocotools')}",
            "metric_variant": "pycocoevalcap Cider (clipping + Gaussian length penalty, score x10), i.e. CIDEr-D-style",
            "tokenization": "PTBTokenizer, lower-case, punctuation removed",
            "scoring_level": "corpus-level",
        },
        "results": results,
        "comparison": comparison,
    }
    args.metrics_output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with args.metrics_output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        delta_columns = [f"{name}_{suffix}" for name in lora_conditions for suffix in ("abs", "pct")]
        writer.writerow(["metric", *predictions, *delta_columns])
        for metric in ("cider", "rouge_l", "bleu_1", "bleu_2", "bleu_3", "bleu_4"):
            values = [results[name][metric] for name in predictions]
            deltas = [
                comparison[name][metric][field]
                for name in lora_conditions
                for field in ("absolute_difference_from_baseline", "percent_difference_from_baseline")
            ]
            writer.writerow([metric, *values, *deltas])

    base = results["baseline"]["cider_per_example"]
    s250 = results["step250"]["cider_per_example"]
    s500 = results["step500"]["cider_per_example"]
    d250 = {k: s250[k] - base[k] for k in keys}
    d500 = {k: s500[k] - base[k] for k in keys}
    d500_250 = {k: s500[k] - s250[k] for k in keys}
    abs_d = {k: abs(d500_250[k]) for k in keys}

    def pick(criterion, scores, reverse, used):
        for key in sorted(scores, key=lambda k: (scores[k] if not reverse else -scores[k], k)):
            if key not in used:
                used.add(key)
                return criterion, key
        raise RuntimeError(f"Could not select {criterion}")

    used: set[str] = set()
    picks = [
        pick("largest_improvement_step500_vs_baseline", d500, True, used),
        pick("largest_regression_step500_vs_baseline", d500, False, used),
        pick("largest_step250_vs_step500_cider_change", abs_d, True, used),
        pick("largest_improvement_step250_vs_baseline", d250, True, used),
        pick("largest_regression_step250_vs_baseline", d250, False, used),
    ]
    median_delta = sorted(d500.values())[len(d500) // 2]
    median_key = min((k for k in keys if k not in used), key=lambda k: (abs(d500[k] - median_delta), k))
    picks.append(("median_delta_step500_vs_baseline", median_key))

    qualitative = []
    for criterion, key in picks:
        row = manifest[key]
        qualitative.append({
            "selection_criterion": criterion,
            "clip_key": key,
            "youtube_id": row["youtube_id"],
            "start_time": row["start_time"],
            "reference_captions": row["reference_captions"],
            "baseline_prediction": predictions["baseline"][key]["prediction"],
            "step250_prediction": predictions["step250"][key]["prediction"],
            "step500_prediction": predictions["step500"][key]["prediction"],
            "per_example_cider": {"baseline": base[key], "step250": s250[key], "step500": s500[key]},
            "cider_delta": {
                "step250_minus_baseline": d250[key],
                "step500_minus_baseline": d500[key],
                "step500_minus_step250": d500_250[key],
            },
        })
    qual_report = {
        "selection_criteria": {
            "largest_improvement_step500_vs_baseline": "top corpus per-example CIDEr gain of step-500 over baseline",
            "largest_regression_step500_vs_baseline": "bottom step-500 vs baseline per-example CIDEr",
            "largest_step250_vs_step500_cider_change": "largest absolute per-example CIDEr difference between checkpoints",
            "largest_improvement_step250_vs_baseline": "top step-250 gain over baseline, not already selected",
            "largest_regression_step250_vs_baseline": "bottom step-250 vs baseline, not already selected",
            "median_delta_step500_vs_baseline": "median step-500 vs baseline CIDEr, not already selected",
            "tie_break": "lower clip_key",
        },
        "n_examples": len(qualitative),
        "examples": qualitative,
    }
    args.qualitative_output.write_text(json.dumps(qual_report, indent=2), encoding="utf-8")

    print(json.dumps({
        "n_clips": len(keys),
        "metrics": {name: {m: results[name][m] for m in ("cider", "rouge_l", "bleu_4")} for name in results},
        "qualitative_clips": [x["clip_key"] for x in qualitative],
    }, indent=2))
    print(f"Wrote {args.metrics_output}, {args.metrics_output.with_suffix('.csv')}, {args.qualitative_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
