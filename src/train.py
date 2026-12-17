"""Train Audio Flamingo 3 LoRA using the tutorial or an experiment config.

This module records the Trainer log history, callback events, GPU/CPU memory,
and checkpoint inventory under reports/checkpoint_c_*.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from .collator import AudioFlamingo3DataCollator
from .config import load_config, resolve_path
from .data import build_full_datasets, build_streaming_datasets
from .model import load_processor, load_training_model

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def gib(value: int) -> float:
    return round(value / 1024**3, 4)


class CheckpointCLogger(TrainerCallback):
    """Record Trainer events and memory without altering training behavior."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.wall_start: float | None = None

    def _memory(self) -> dict[str, Any]:
        if not torch.cuda.is_available():
            return {}
        return {
            "gpu_allocated_gib": gib(torch.cuda.memory_allocated()),
            "gpu_reserved_gib": gib(torch.cuda.memory_reserved()),
        }

    def on_train_begin(self, args, state, control, **kwargs):
        self.wall_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        self.events.append(
            {"event": "train_begin", "step": state.global_step, "time": time.time(), **self._memory()}
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        event: dict[str, Any] = {"event": "log", "step": state.global_step}
        for key, value in logs.items():
            event[key] = value if isinstance(value, (int, float, str, bool)) or value is None else str(value)
        event.update(self._memory())
        self.events.append(event)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        event: dict[str, Any] = {"event": "evaluate", "step": state.global_step}
        if metrics:
            for key, value in metrics.items():
                event[key] = value if isinstance(value, (int, float, str, bool)) or value is None else str(value)
        event.update(self._memory())
        self.events.append(event)

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        files = []
        if checkpoint.is_dir():
            files = [
                {"path": str(path.relative_to(checkpoint)), "bytes": path.stat().st_size}
                for path in sorted(checkpoint.rglob("*"))
                if path.is_file()
            ]
        self.events.append(
            {"event": "save", "step": state.global_step, "path": str(checkpoint), "files": files}
        )

    def on_train_end(self, args, state, control, **kwargs):
        self.events.append(
            {
                "event": "train_end",
                "step": state.global_step,
                "time": time.time(),
                "peak_gpu_allocated_gib": gib(torch.cuda.max_memory_allocated()),
                "peak_gpu_reserved_gib": gib(torch.cuda.max_memory_reserved()),
                **self._memory(),
            }
        )


def inventory(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    return [
        {"path": str(path.relative_to(directory)), "bytes": path.stat().st_size}
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]


def save_run_records(
    *,
    trainer: Trainer,
    callback: CheckpointCLogger,
    cfg: dict[str, Any],
    output_dir: Path,
    started_at: str,
    train_metrics: dict[str, Any] | None,
    error: str | None,
) -> Path:
    reports_dir = resolve_path(cfg, "reports_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)

    log_path = reports_dir / "checkpoint_c_trainer_log_history.json"
    log_path.write_text(json.dumps(trainer.state.log_history, indent=2, default=str), encoding="utf-8")

    events_path = reports_dir / "checkpoint_c_callback_events.json"
    events_path.write_text(json.dumps(callback.events, indent=2, default=str), encoding="utf-8")

    files = inventory(output_dir)
    base_weight_files = [
        item
        for item in files
        if item["path"].startswith("model-") and item["path"].endswith(".safetensors")
    ]
    summary = {
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model_id": cfg["model"]["id"],
        "model_revision": cfg["model"]["revision"],
        "dataset_id": cfg["dataset"]["id"],
        "dataset_revision": cfg["dataset"]["revision"],
        "seed": int(cfg["seed"]),
        "output_dir": str(output_dir),
        "global_step": int(trainer.state.global_step),
        "expected_steps": int(trainer.state.max_steps),
        "final_step_ok": error is None and trainer.state.global_step == trainer.state.max_steps,
        "epoch": trainer.state.epoch,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "train_metrics": train_metrics,
        "trainer_log_history_path": str(log_path),
        "callback_events_path": str(events_path),
        "peak_gpu_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_gib": gib(torch.cuda.max_memory_reserved()),
        "gpu_total_gib": gib(torch.cuda.get_device_properties(0).total_memory),
        "gpu_headroom_gib": round(
            gib(torch.cuda.get_device_properties(0).total_memory) - gib(torch.cuda.max_memory_reserved()), 4
        ),
        "cpu_rss_gib": gib(psutil.Process().memory_info().rss) if psutil else None,
        "output_files": files,
        "base_weight_files_in_output": base_weight_files,
        "contains_base_weights": bool(base_weight_files),
        "error": error,
    }
    summary_path = reports_dir / "checkpoint_c_training_summary.json"
    temporary_summary = summary_path.with_suffix(".tmp")
    temporary_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary_summary.replace(summary_path)
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="YAML configuration (defaults to the tutorial)")
    parser.add_argument("--resume", action="store_true", help="Resume the last checkpoint if one exists")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Launch training. Without this flag the script prints the plan and exits.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    assistant_only = bool(cfg["dataset"].get("assistant_only_labels", False))
    full_split = "validation_split" in cfg["dataset"]

    output_dir = resolve_path(cfg, "checkpoint_dir")
    plan = {
        "model": cfg["model"],
        "dataset": cfg["dataset"],
        "lora": cfg["lora"],
        "training": {**cfg["training"], "output_dir": str(output_dir), "seed": seed},
    }
    print(json.dumps(plan, indent=2))

    if not args.run:
        print("\nDry run only. Re-run with --run to start training.")
        return

    # Each assistant-only run owns its output directory, including its checkpoints.
    output_dir.mkdir(parents=True, exist_ok=not assistant_only or args.resume)
    resume_checkpoint = get_last_checkpoint(str(output_dir)) if args.resume else None
    reports_dir = resolve_path(cfg, "reports_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)
    config_record = reports_dir / "checkpoint_c_training_config.json"
    if resume_checkpoint and json.loads(config_record.read_text(encoding="utf-8")) != plan:
        raise ValueError("Training configuration changed since the checkpoint was saved")
    config_record.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    set_seed(seed)
    started_at = datetime.now(timezone.utc).isoformat()

    processor = load_processor(cfg)
    if full_split:
        train_dataset, eval_dataset = build_full_datasets(
            cfg, cfg["dataset"]["split"], cfg["dataset"]["validation_split"]
        )
    else:
        train_dataset, eval_dataset = build_streaming_datasets(cfg)
    data_collator = AudioFlamingo3DataCollator(
        processor, cfg["dataset"]["instruction"], assistant_only=assistant_only
    )
    model = load_training_model(cfg)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        seed=seed,
        **cfg["training"],
    )

    callback = CheckpointCLogger()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[callback],
    )

    train_metrics: dict[str, Any] | None = None
    error: str | None = None
    try:
        train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
        train_metrics = dict(train_result.metrics)
        if trainer.state.global_step != trainer.state.max_steps:
            error = f"Training stopped at global_step={trainer.state.global_step}, expected {trainer.state.max_steps}"
        elif full_split and (trainer.state.epoch or 0) < float(cfg["training"]["num_train_epochs"]) - 1e-6:
            error = f"Full-dataset training stopped before completing the configured epochs: {trainer.state.epoch}"
    except BaseException as exc:  # preserve partial logs on interruption/OOM
        error = f"{type(exc).__name__}: {exc}"
        save_run_records(
            trainer=trainer,
            callback=callback,
            cfg=cfg,
            output_dir=output_dir,
            started_at=started_at,
            train_metrics=train_metrics,
            error=error,
        )
        raise

    if error is None:
        trainer.save_model()
        processor.save_pretrained(str(output_dir))
        print(f"Saved final LoRA adapter and processor to {output_dir}")

    summary_path = save_run_records(
        trainer=trainer,
        callback=callback,
        cfg=cfg,
        output_dir=output_dir,
        started_at=started_at,
        train_metrics=train_metrics,
        error=error,
    )
    print(f"Training summary: {summary_path}")
    print(json.dumps({"global_step": trainer.state.global_step, "train_metrics": train_metrics}, indent=2))
    if error is not None:
        raise SystemExit(error)
    print("TRAINING_COMPLETE")


if __name__ == "__main__":
    main()
