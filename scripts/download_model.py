"""Download generator + Typhoon pre-guardrail weights for offline / Docker bake."""

from __future__ import annotations

import argparse
import os


DEFAULTS = [
    ("MODEL_NAME", "Qwen/Qwen2.5-3B-Instruct", "MODEL_DIR", "weights/qwen"),
    (
        "PRE_GUARDRAIL_MODEL",
        "typhoon-ai/typhoon2-safety-preview",
        "PRE_GUARDRAIL_DIR",
        "weights/typhoon_safety",
    ),
]


def download_one(repo_id: str, out_dir: str) -> str:
    from huggingface_hub import snapshot_download

    print(f"Downloading {repo_id} -> {out_dir}")
    return snapshot_download(
        repo_id=repo_id,
        local_dir=out_dir,
        local_dir_use_symlinks=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download 3B + Typhoon pre-guardrail")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download generator + pre-guardrail",
    )
    parser.add_argument("--model", default=None, help="Single HF repo id")
    parser.add_argument("--out", default=None, help="Single output directory")
    args = parser.parse_args()

    if args.model and args.out:
        download_one(args.model, args.out)
        return 0

    if not args.all and not (args.model or args.out):
        args.all = True

    if args.all:
        for name_env, default_name, dir_env, default_dir in DEFAULTS:
            repo = os.environ.get(name_env, default_name)
            out = os.environ.get(dir_env, default_dir)
            download_one(repo, out)
        print("All downloads complete.")
        return 0

    parser.error("Use --all, or both --model and --out")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
