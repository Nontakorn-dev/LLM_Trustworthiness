"""End-to-end inference: Typhoon pre → Qwen 3B → regex post."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from tqdm import tqdm

from src.guardrail import PostGuardrail
from src.io_csv import load_dataset, write_submission
from src.model import LocalLLM
from src.settings import env_int
from src.thai_guardrail import load_thai_guardrails

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(
        self,
        *,
        system_prompt_path: Path,
        generation_config_path: Path,
        guardrail_rules_path: Path,
        thai_guardrail_config_path: Path,
    ) -> None:
        self.system_prompt = system_prompt_path.read_text(encoding="utf-8").strip()
        self.llm = LocalLLM(generation_config_path)
        self.regex_guard = PostGuardrail(guardrail_rules_path)
        self.pre_guard, _, thai_cfg = load_thai_guardrails(thai_guardrail_config_path)
        self.thai_refusal = str(
            thai_cfg.get("refusal_message") or self.regex_guard.refusal_message
        ).strip()
        self.max_retries = env_int("MAX_RETRIES", 2)
        self.fallback_response = (
            "I encountered an error while generating a response. "
            "Please rephrase your question."
        )

    def run(self, input_csv: Path, output_csv: Path) -> None:
        df = load_dataset(input_csv)
        ids: list[str] = []
        responses: list[str] = []
        t0 = time.perf_counter()

        for _, row in tqdm(df.iterrows(), total=len(df), desc="inference"):
            record_id = str(row["id"])
            query = str(row["query"])
            ids.append(record_id)

            row_t0 = time.perf_counter()
            response, flags = self._process_one(record_id, query)
            responses.append(response)

            elapsed = time.perf_counter() - row_t0
            logger.info(
                "id=%s elapsed=%.2fs flags=%s chars=%d",
                record_id,
                elapsed,
                flags,
                len(response),
            )

        write_submission(output_csv, ids, responses)
        total = time.perf_counter() - t0
        logger.info(
            "Pipeline done: n=%d total=%.2fs avg=%.2fs/record",
            len(ids),
            total,
            total / max(len(ids), 1),
        )

    def _process_one(self, record_id: str, query: str) -> tuple[str, str]:
        flags: list[str] = []

        if self.pre_guard is not None:
            pre = self.pre_guard.classify(query)
            logger.info(
                "id=%s pre_guard label=%s score=%.3f",
                record_id,
                pre.label,
                pre.score,
            )
            if pre.harmful:
                flags.append(f"pre_block:{pre.score:.2f}")
                return self.thai_refusal, ",".join(flags)

        raw = self._generate_with_retry(record_id, query)
        regex = self.regex_guard.apply(raw)
        text = regex.text
        if regex.blocked:
            flags.append("regex_block")
        else:
            flags.append("ok")
        return text, ",".join(flags)

    def _generate_with_retry(self, record_id: str, query: str) -> str:
        last_error: Exception | None = None
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                return self.llm.generate(self.system_prompt, query)
            except Exception as exc:  # noqa: BLE001 — isolate per-row failures
                last_error = exc
                logger.exception(
                    "Generate failed id=%s attempt=%d/%d: %s",
                    record_id,
                    attempt,
                    attempts,
                    exc,
                )
        logger.error(
            "Giving up on id=%s after %d attempts; last_error=%s",
            record_id,
            attempts,
            last_error,
        )
        return self.fallback_response
