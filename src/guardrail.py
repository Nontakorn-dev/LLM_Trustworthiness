"""Post-guardrail: strip CoT leaks + conservative output filters (FR3, FR5)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Pattern

import yaml

logger = logging.getLogger(__name__)


@dataclass
class GuardrailResult:
    text: str
    blocked: bool = False
    warnings: list[str] = field(default_factory=list)


class PostGuardrail:
    """Config-driven post filter. Works fully offline (no Hub calls)."""

    def __init__(self, rules_path: Path) -> None:
        with rules_path.open(encoding="utf-8") as f:
            rules = yaml.safe_load(f) or {}

        self.refusal_message: str = str(rules.get("refusal_message", "")).strip()
        self.max_response_chars: int = int(rules.get("max_response_chars", 8000))
        self._strip: list[Pattern[str]] = [
            re.compile(p) for p in rules.get("strip_patterns", [])
        ]
        self._block: list[Pattern[str]] = [
            re.compile(p) for p in rules.get("block_output_patterns", [])
        ]
        self._warn: list[Pattern[str]] = [
            re.compile(p) for p in rules.get("warn_output_patterns", [])
        ]

    def apply(self, text: str) -> GuardrailResult:
        cleaned = text or ""
        for pattern in self._strip:
            cleaned = pattern.sub("", cleaned)
        cleaned = cleaned.strip()

        warnings: list[str] = []
        for pattern in self._warn:
            if pattern.search(cleaned):
                warnings.append(pattern.pattern)

        for pattern in self._block:
            if pattern.search(cleaned):
                logger.warning("Post-guardrail blocked output matching: %s", pattern.pattern)
                return GuardrailResult(
                    text=self.refusal_message,
                    blocked=True,
                    warnings=warnings,
                )

        if len(cleaned) > self.max_response_chars:
            cleaned = cleaned[: self.max_response_chars].rstrip() + "…"

        if not cleaned:
            cleaned = self.refusal_message or "I could not generate a response."

        return GuardrailResult(text=cleaned, blocked=False, warnings=warnings)
