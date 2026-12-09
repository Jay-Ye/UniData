"""Upload a converted dataset to the Hugging Face Hub.

    python scripts/upload_hf.py <merged_dir> <owner>/<repo> [--private]

Authenticate first with ``hf auth login`` or the ``HF_TOKEN`` environment variable.
The upload is resumable: rerun the same command after an interruption.
"""
from __future__ import annotations

import argparse

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="converted dataset root (the merged dir)")
    ap.add_argument("repo_id", help="target dataset repository, <owner>/<name>")
    ap.add_argument("--private", action="store_true", help="create the repository as private")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_large_folder(repo_id=args.repo_id, repo_type="dataset", folder_path=args.folder)


if __name__ == "__main__":
    main()
