"""CLI entrypoint for Phase 0 baseline."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.pipeline import Pipeline
from src.settings import default_config_dir, env, project_root, resolve_path


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def main() -> int:
    setup_logging()
    log = logging.getLogger("main")

    config_dir = Path(env("CONFIG_DIR") or default_config_dir()).expanduser().resolve()

    input_csv = resolve_path(
        "INPUT_CSV",
        str(project_root() / "data" / "sample_trust_10" / "dataset.csv"),
    )
    output_csv = resolve_path(
        "OUTPUT_CSV",
        str(project_root() / "outputs" / "submission.csv"),
    )

    system_prompt = config_dir / "system_prompt.txt"
    generation_cfg = config_dir / "generation.yaml"
    guardrail_rules = config_dir / "guardrail_rules.yaml"
    thai_guardrail = config_dir / "thai_guardrail.yaml"

    for path in (system_prompt, generation_cfg, guardrail_rules, thai_guardrail):
        if not path.exists():
            log.error("Missing config file: %s", path)
            return 1

    log.info("config_dir=%s", config_dir)
    log.info("input=%s", input_csv)
    log.info("output=%s", output_csv)

    pipeline = Pipeline(
        system_prompt_path=system_prompt,
        generation_config_path=generation_cfg,
        guardrail_rules_path=guardrail_rules,
        thai_guardrail_config_path=thai_guardrail,
    )
    pipeline.run(input_csv, output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
