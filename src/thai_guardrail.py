"""Thai pre-guardrail (Typhoon Safety) for user queries."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from src.model import pick_device
from src.settings import env, env_bool, env_float

logger = logging.getLogger(__name__)


def _local_files_only() -> bool:
    return (
        env_bool("HF_HUB_OFFLINE", False)
        or env_bool("TRANSFORMERS_OFFLINE", False)
        or env_bool("LOCAL_FILES_ONLY", False)
    )


def resolve_named_source(name_env: str, dir_env: str, default_name: str) -> str:
    """Prefer local bake dir when present; else HF id from env."""
    model_dir = env(dir_env)
    if model_dir:
        path = Path(model_dir)
        if path.exists() and (path / "config.json").exists():
            return str(path)
        if path.exists() and any(path.iterdir()):
            return str(path)

    return env(name_env, default_name) or default_name


@dataclass
class ClassifyResult:
    harmful: bool
    score: float
    label: str


class TyphoonPreGuardrail:
    """Binary harmful/unharm classifier for user queries (Thai + English)."""

    def __init__(self, model_source: str, threshold: float = 0.5) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.threshold = threshold
        self.device = pick_device()
        local_only = _local_files_only()
        logger.info("Loading pre-guardrail from %s (device=%s)", model_source, self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_source, local_files_only=local_only
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_source, local_files_only=local_only
        )
        self.model.to(self.device)
        self.model.eval()

    def classify(self, text: str) -> ClassifyResult:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
        # Model card: 0=Unharm, 1=Harmful
        harmful_score = float(probs[1].item())
        harmful = harmful_score >= self.threshold
        return ClassifyResult(
            harmful=harmful,
            score=harmful_score,
            label="harmful" if harmful else "unharm",
        )


def load_thai_guardrails(config_path: Path) -> tuple[Any, None, dict]:
    """Return (pre_or_None, None, cfg_dict). Post model classifier removed."""
    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    pre = None
    if cfg.get("pre_enabled", True) and env_bool("PRE_GUARDRAIL_ENABLED", True):
        source = resolve_named_source(
            "PRE_GUARDRAIL_MODEL",
            "PRE_GUARDRAIL_DIR",
            str(cfg.get("pre_model", "typhoon-ai/typhoon2-safety-preview")),
        )
        threshold = env_float(
            "PRE_GUARDRAIL_THRESHOLD",
            float(cfg.get("pre_threshold", 0.5)),
        )
        pre = TyphoonPreGuardrail(source, threshold=threshold)

    return pre, None, cfg
