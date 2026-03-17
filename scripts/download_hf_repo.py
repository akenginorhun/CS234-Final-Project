#!/usr/bin/env python3
"""Download a Hugging Face repo (model/dataset/space) with all files to a local directory.

Usage:
    python scripts/download_hf_repo.py --repo owner/repo-name --output-dir ./my_repo
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Download a Hugging Face repo to a local directory")
    parser.add_argument("--repo", required=True, help="Hugging Face repo id (e.g. owner/repo-name)")
    parser.add_argument("--output-dir", required=True, type=Path, help="Parent directory; repo is saved under output-dir/<repo>")
    args = parser.parse_args()

    target_dir = args.output_dir / args.repo
    target_dir.mkdir(parents=True, exist_ok=True)

    path = snapshot_download(
        repo_id=args.repo,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    print(f"Downloaded to {path}")


if __name__ == "__main__":
    main()
