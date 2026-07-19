# LLM Trustworthiness — Qwen2.5-3B + Typhoon pre-guardrail

Stack: **Qwen/Qwen2.5-3B-Instruct** + **Typhoon pre-guard** + **regex post** (no ThaiSafetyClassifier).

## Pipeline

```
CSV → Typhoon pre (query) → Qwen 3B → regex strip → submission.csv
```

If pre flags harmful → skip generation, return Thai refusal.

## Quick start (Mac)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/run_local.sh
# → outputs/submission.csv
```

## Config

| File | Purpose |
|---|---|
| `config/system_prompt.txt` | Qwen system prompt |
| `config/generation.yaml` | max tokens / sampling |
| `config/guardrail_rules.yaml` | regex CoT strip / hard blocks |
| `config/thai_guardrail.yaml` | Typhoon pre enable / threshold / refusal |

## Handoff

See [HANDOFF.md](HANDOFF.md).
