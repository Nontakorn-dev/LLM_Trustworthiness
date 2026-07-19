"""Environment and path helpers."""

from __future__ import annotations

import os
from pathlib import Path


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def env_bool(name: str, default: bool = False) -> bool:
    raw = env(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    raw = env(name)
    if raw is None:
        return default
    return int(raw)


def env_float(name: str, default: float) -> float:
    raw = env(name)
    if raw is None:
        return default
    return float(raw)


def resolve_path(name: str, default: str) -> Path:
    return Path(env(name, default)).expanduser().resolve()


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_config_dir() -> Path:
    docker_cfg = Path("/model/config")
    if docker_cfg.is_dir():
        return docker_cfg
    return project_root() / "config"
