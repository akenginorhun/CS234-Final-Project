#!/usr/bin/env python3
"""Upload a directory directly to Hugging Face Hub."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main():
    p = argparse.ArgumentParser(description="Upload a directory to HF.")
    p.add_argument("--input-dir", type=Path, required=True, help="Local directory to upload")
    p.add_argument("--repo-name", required=True, help="HF repo id, e.g. akenginorhun/somename")
    p.add_argument("--repo-type", default="model", choices=("dataset", "model", "space"))
    args = p.parse_args()

    path = args.input_dir.resolve()
    if not path.is_dir():
        raise SystemExit(f"Not a directory: {path}")

    api = HfApi()
    api.create_repo(repo_id=args.repo_name, repo_type=args.repo_type, exist_ok=True)
    api.upload_folder(
        folder_path=str(path),
        repo_id=args.repo_name,
        repo_type=args.repo_type,
    )
    print(f"Uploaded {path} -> {args.repo_name}")


if __name__ == "__main__":
    main()
