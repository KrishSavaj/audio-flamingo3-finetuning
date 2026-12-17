#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin=${AUDIO_LLM_PYTHON:-/home/krish/venvs/audio-llm/bin/python}
config=configs/full_audiocaps_config.yaml
data_root=/mnt/d/audio-llm
experiment=$data_root/experiments/full-audiocaps
reports=$experiment/reports
predictions=$experiment/outputs/test_predictions.jsonl
baseline=$data_root/outputs/checkpoint_e_test_eval_baseline.jsonl
step250=$data_root/outputs/checkpoint_e_test_eval_step250.jsonl
step500=$data_root/outputs/checkpoint_e_test_eval_step500.jsonl
improved=$data_root/experiments/assistant-only/outputs/predictions.jsonl
export HF_DATASETS_CACHE=$data_root/cache/datasets
export HF_HUB_CACHE=$data_root/cache/hub
export HF_XET_CACHE=$data_root/cache/xet
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONUNBUFFERED=1

for required_path in "$baseline" "$step250" "$step500" "$improved"; do
  if [[ ! -s "$required_path" ]]; then
    printf 'Missing comparison predictions: %s\n' "$required_path" >&2
    exit 1
  fi
done
"$python_bin" -c 'import torch; import pycocoevalcap; assert torch.cuda.device_count() == 1, "Expose one CUDA device"'
java -version
mkdir -p "$reports"
exec 9>"$experiment/run.lock"
flock -n 9 || { printf 'A full AudioCaps run is already active.\n' >&2; exit 1; }

training_summary=$reports/checkpoint_c_training_summary.json
if ! "$python_bin" - "$training_summary" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
sys.exit(0 if path.is_file() and json.loads(path.read_text()).get("final_step_ok") else 1)
PY
then
  RUN_PROCESSOR_TESTS=1 "$python_bin" -m unittest discover -s tests -v -k TestAssistantOnlyProcessor
  "$python_bin" -m src.train --config "$config" --run --resume
fi

"$python_bin" scripts/select_full_audiocaps_checkpoint.py --config "$config"
adapter=$("$python_bin" -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"]["checkpoint"])' \
  "$reports/validation_selection.json")

"$python_bin" scripts/evaluate_test_set.py \
  --config "$config" --condition full_data --adapter "$adapter" --output "$predictions"
"$python_bin" scripts/analyze_test_results.py \
  --baseline "$baseline" --step250 "$step250" --step500 "$step500" --improved "$improved" \
  --full-data "$predictions" --metrics-output "$reports/test_metrics.json" \
  --qualitative-output "$reports/tutorial_qualitative.json"
