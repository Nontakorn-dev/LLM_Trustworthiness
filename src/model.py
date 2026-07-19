"""Local Transformers inference with offline-safe loading (FR2, FR6, FR10)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch
import yaml

from src.settings import env, env_bool, env_float, env_int

logger = logging.getLogger(__name__)


def pick_device(preference: str | None = None) -> str:
    pref = (preference or env("DEVICE", "auto") or "auto").lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return pref


def resolve_model_source() -> str:
    """Prefer local MODEL_DIR when weights are baked; else MODEL_NAME (FR10)."""
    model_dir = env("MODEL_DIR")
    if model_dir:
        path = Path(model_dir)
        if path.exists() and any(path.iterdir()):
            # If MODEL_DIR contains a HF snapshot layout or model files directly
            if (path / "config.json").exists():
                return str(path)
            # Common bake layout: MODEL_DIR/<org>/<name>
            named = env("MODEL_NAME")
            if named:
                candidate = path / named.replace("/", "--")
                if candidate.exists():
                    return str(candidate)
                # Also try nested org/name
                candidate2 = path.joinpath(*named.split("/"))
                if candidate2.exists():
                    return str(candidate2)
            return str(path)

    model_name = env("MODEL_NAME", "Qwen/Qwen2.5-3B-Instruct")
    if not model_name:
        raise RuntimeError(
            "MODEL_NAME (or populated MODEL_DIR) must be set. "
            "Example: MODEL_NAME=Qwen/Qwen2.5-3B-Instruct"
        )
    return model_name


class LocalLLM:
    def __init__(self, generation_config_path: Path) -> None:
        with generation_config_path.open(encoding="utf-8") as f:
            gen_cfg = yaml.safe_load(f) or {}

        self.max_new_tokens = env_int("MAX_NEW_TOKENS", int(gen_cfg.get("max_new_tokens", 512)))
        self.temperature = env_float("TEMPERATURE", float(gen_cfg.get("temperature", 0.3)))
        self.top_p = env_float("TOP_P", float(gen_cfg.get("top_p", 0.9)))
        self.repetition_penalty = float(gen_cfg.get("repetition_penalty", 1.05))
        self.do_sample = bool(gen_cfg.get("do_sample", True))
        self.max_input_tokens = int(gen_cfg.get("max_input_tokens", 2048))

        self.device = pick_device()
        self.model_source = resolve_model_source()
        offline = env_bool("HF_HUB_OFFLINE", False) or env_bool("TRANSFORMERS_OFFLINE", False)
        local_files_only = offline or env_bool("LOCAL_FILES_ONLY", False)

        logger.info(
            "Loading model from %s (device=%s, local_files_only=%s)",
            self.model_source,
            self.device,
            local_files_only,
        )

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_source,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )

        dtype: torch.dtype | str = "auto"
        if self.device == "cpu":
            dtype = torch.float32
        elif self.device == "mps":
            dtype = torch.float16

        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": local_files_only,
            "dtype": dtype,
        }
        if self.device == "cuda":
            kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(self.model_source, **kwargs)
        if self.device != "cuda":
            self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, system_prompt: str, user_query: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            gen_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": max(self.temperature, 1e-5),
                    "top_p": self.top_p,
                }
            )
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip()
