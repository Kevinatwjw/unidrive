"""Upload a local file to a Hugging Face dataset repository.

Security note:
  - Do NOT hardcode your Hugging Face token in this file.
  - Export it via an environment variable (default: HF_TOKEN).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload a file to a Hugging Face dataset repository."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Repo id, e.g. Kevinwjw/nuScenes-dataset",
    )
    parser.add_argument(
        "--local-file",
        required=True,
        help="Local file path to upload, e.g. /root/autodl-tmp/data/x.tar.gz",
    )
    parser.add_argument(
        "--remote-name",
        required=True,
        help="Remote path in repo, e.g. bev_layout/x.tar.gz",
    )
    parser.add_argument("--commit-message", required=True, help="Commit message")
    parser.add_argument(
        "--commit-description",
        default="",
        help="Optional commit description/body",
    )
    parser.add_argument(
        "--repo-type",
        default="dataset",
        choices=["dataset", "model", "space"],
        help="Repo type (default: dataset)",
    )
    parser.add_argument(
        "--create-repo-if-missing",
        action="store_true",
        help="Create the repo if it does not exist.",
    )
    parser.add_argument(
        "--token-env",
        default="HF_TOKEN",
        help="Environment variable name holding your HF token (default: HF_TOKEN).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    token = os.getenv(args.token_env)
    if not token:
        raise SystemExit(
            f"Missing token. Please set environment variable {args.token_env}."
        )

    local_path = Path(args.local_file)
    if not local_path.exists():
        raise SystemExit(f"Local file not found: {local_path}")

    api = HfApi(token=token)

    if args.create_repo_if_missing:
        api.create_repo(repo_id=args.repo_id, repo_type=args.repo_type, exist_ok=True)

    size_gb = local_path.stat().st_size / (1024**3)
    print(f"Repo: {args.repo_id} ({args.repo_type})")
    print(f"Local: {local_path}  ({size_gb:.2f} GB)")
    print(f"Remote: {args.remote_name}")

    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=args.remote_name,
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        commit_message=args.commit_message,
        commit_description=args.commit_description,
        run_as_future=False,
    )

    print("Upload finished.")


if __name__ == "__main__":
    main()

