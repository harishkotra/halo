"""Publish the TraceProof writeup and demo as a public Hugging Face Space.

    python projects/traceproof/writeup/publish_space.py

Static Space, two files: index.html (the writeup) and demo.html (real generations from both
models). Reads HF_TOKEN from the environment, or from the .env at the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SPACE_ID = "harishkotra/traceproof"


def token() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    for name in (".env", ".env.local"):
        path = REPO_ROOT / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no HF_TOKEN in the environment or .env")


def main() -> None:
    api = HfApi(token=token())
    api.create_repo(repo_id=SPACE_ID, repo_type="space", space_sdk="static", exist_ok=True, private=False)
    api.upload_file(
        path_or_fileobj=str(HERE / "index.html"),
        path_in_repo="index.html",
        repo_id=SPACE_ID,
        repo_type="space",
        commit_message="TraceProof writeup",
    )
    api.upload_file(
        path_or_fileobj=str(HERE / "demo.html"),
        path_in_repo="demo.html",
        repo_id=SPACE_ID,
        repo_type="space",
        commit_message="Demo: real generations from both models on the 80 held-out traces",
    )
    print(f"https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()
