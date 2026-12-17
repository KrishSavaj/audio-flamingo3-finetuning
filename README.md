# CRL7007 Project 5 · Audio Flamingo 3 captioning on AudioCaps

**Krish Savaj (2025JTM2075) and Harsh Agarwal (2025JTM2039)**

We generate text captions from an audio clip and the instruction “Describe the audio.” The code covers data preparation, LoRA fine-tuning, command-line inference, and caption scoring.

| Path | Purpose |
|---|---|
| `src/` | Data loading, label masking, model loading, training, and inference |
| `configs/` | Tutorial, assistant-only, and full-data experiment settings |
| `scripts/` | Test audio preparation, checkpoint evaluation, and metric computation |
| `tests/` | Preprocessing and processor checks |
| `reports/` | Fixed 883-clip test manifest, tutorial evaluation manifest, initial benchmark scores, and environment record |

## Setup

We used Python 3.12, CUDA PyTorch, and one NVIDIA RTX A6000. Install Java and expose it on `PATH` for the PTB tokenizer used by the scoring scripts.

```bash
python -m pip install -r requirements.txt
```

The ZIP contains source and evaluation metadata. The model weights, saved LoRA adapters, and cached audio are separate runtime inputs. The configurations pin the [Audio Flamingo 3 checkpoint](https://huggingface.co/nvidia/audio-flamingo-3-hf) and [OpenSound AudioCaps dataset](https://huggingface.co/datasets/OpenSound/AudioCaps). The model loader uses the configured local directory when present and otherwise loads the pinned checkpoint from Hugging Face.

## Inference

Run commands from the archive's top-level project directory in the configured Python environment. To caption a WAV file with the pretrained model, use:

```bash
python -m src.inference --audio /path/to/example.wav
```

Pass `--adapter /path/to/checkpoint-2118` if you have the selected full-data LoRA weights. To evaluate the pretrained model on the fixed test manifest, first prepare the cache and then generate captions:

```bash
python scripts/prepare_test_audio.py
python scripts/evaluate_test_set.py --condition baseline --output results/baseline.jsonl
```

The preparation script writes 16 kHz mono `.npy` files to `/mnt/d/audio-llm/datasets/audiocaps_test_audio_16k`. The evaluation script accepts `--audio-dir` for an existing cache in another location. For a fine-tuned evaluation, supply the matching `--condition` and `--adapter`.

## Training and scoring

```bash
python -m src.train --config configs/tutorial_config.yaml --run
python -m src.train --config configs/assistant_only_config.yaml --run
python -m src.train --config configs/full_audiocaps_config.yaml --run
python scripts/select_full_audiocaps_checkpoint.py --config configs/full_audiocaps_config.yaml
```

The first two configs use 1,000 training rows. The full-data config uses 45,178 training rows and selects a checkpoint on the official validation split. Use `scripts/analyze_test_results.py --help` for the prediction inputs and output paths for CIDEr, ROUGE-L, and BLEU scoring.

The shell wrappers reflect the original WSL layout under `/mnt/d/audio-llm` and expect comparison predictions from earlier runs at the paths specified in each script. Set `AUDIO_LLM_PYTHON` to select your interpreter. For a different storage layout, update the configuration paths and the cache or wrapper paths you use.

[Hugging Face tutorial](https://huggingface.co/docs/transformers/main/tasks/audio_text_to_text) · [Audio Flamingo 3 paper](https://arxiv.org/abs/2507.08128)
