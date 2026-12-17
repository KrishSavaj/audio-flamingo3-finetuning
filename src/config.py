"""Configuration loading for the Audio Flamingo 3 tutorial replication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "tutorial_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config and resolve project-relative report paths."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {config_path} did not parse to a mapping")

    reports = Path(cfg["paths"]["reports_dir"])
    if not reports.is_absolute():
        cfg["paths"]["reports_dir"] = str(PROJECT_ROOT / reports)
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a path from cfg['paths'], relative to the project root if needed."""
    path = Path(cfg["paths"][key])
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_root() -> Path:
    return PROJECT_ROOT
