#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin=${AUDIO_LLM_PYTHON:-/home/krish/venvs/audio-llm/bin/python}
config=configs/assistant_only_config.yaml
data_root=/mnt/d/audio-llm
experiment=$data_root/experiments/assistant-only
adapter=$experiment/checkpoints
predictions=$experiment/outputs/predictions.jsonl
baseline=$data_root/outputs/checkpoint_e_test_eval_baseline.jsonl
step250=$data_root/outputs/checkpoint_e_test_eval_step250.jsonl
step500=$data_root/outputs/checkpoint_e_test_eval_step500.jsonl
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$data_root/cache/datasets}

for required_path in "$baseline" "$step250" "$step500"; do
  if [[ ! -s "$required_path" ]]; then
    printf 'Missing tutorial predictions: %s\n' "$required_path" >&2
    exit 1
  fi
done
"$python_bin" -c 'import torch; import pycocoevalcap; assert torch.cuda.is_available(), "CUDA is required"'
java -version

if [[ ! -s "$adapter/adapter_model.safetensors" || ! -s "$adapter/adapter_config.json" || ! -s "$experiment/reports/checkpoint_c_training_summary.json" ]]; then
  RUN_PROCESSOR_TESTS=1 "$python_bin" -m unittest discover -s tests -v -k TestAssistantOnlyProcessor
  "$python_bin" -m src.train --config "$config" --run
fi

"$python_bin" scripts/evaluate_test_set.py \
  --config "$config" --condition improved --adapter "$adapter" --output "$predictions"
"$python_bin" scripts/analyze_test_results.py \
  --baseline "$baseline" --step250 "$step250" --step500 "$step500" \
  --improved "$predictions" --metrics-output "$experiment/reports/test_metrics.json" \
  --qualitative-output "$experiment/reports/tutorial_qualitative.json"
