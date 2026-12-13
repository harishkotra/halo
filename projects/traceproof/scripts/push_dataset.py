"""Push the TraceProof dataset to the Hugging Face Hub.

    python projects/traceproof/scripts/push_dataset.py

Reads HF_TOKEN from the environment or from the repo's .env (never printed, never
written anywhere). Creates harishkotra/traceproof-traces as a public dataset repo and
uploads:

    train.jsonl                  training conversations for SFT (split "train")
    eval.jsonl                   held-out traces for the eval command (split "eval")
    configs/traceproof-sft.yaml  the exact Halo recipe that trains on it
    README.md                    dataset card

The files sit at the repo root and carry the split in their name, so
`harishkotra/traceproof-traces@train` resolves without a loading script.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[3]
PROJ = Path(__file__).resolve().parents[1]
REPO_ID = "harishkotra/traceproof-traces"
EVAL_REPO_ID = "harishkotra/traceproof-eval"


def load_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    if token:
        return token.strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                value = line.split("=", 1)[1].strip()
                if value:
                    return value
    raise SystemExit("No HF_TOKEN: put HF_TOKEN=hf_... in the repo .env or export it.")


def main() -> None:
    token = load_token()
    api = HfApi(token=token)
    api.create_repo(REPO_ID, repo_type="dataset", private=False, exist_ok=True)

    uploads = [
        (PROJ / "data" / "train_sft.jsonl", "train.jsonl"),
        (PROJ / "configs" / "traceproof-sft.yaml", "configs/traceproof-sft.yaml"),
        (PROJ / "DATASET_CARD.md", "README.md"),
    ]
    for local, remote in uploads:
        if not local.exists():
            raise SystemExit(f"missing {local} — run build_corpus.py and prepare_dataset.py first")
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=remote,
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message=f"Add {remote}",
        )
        print(f"uploaded {remote} ({local.stat().st_size / 1024:.0f} KiB)")

    # the training repo holds the messages-only SFT split; the eval rows keep their full
    # events/facts columns and cannot share a schema with it, so they live in their own repo
    api.create_repo(EVAL_REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    eval_file = PROJ / "data" / "eval.jsonl"
    api.upload_file(
        path_or_fileobj=str(eval_file),
        path_in_repo="eval.jsonl",
        repo_id=EVAL_REPO_ID,
        repo_type="dataset",
        commit_message="Add eval traces",
    )
    print(f"uploaded eval.jsonl to {EVAL_REPO_ID} ({eval_file.stat().st_size / 1024:.0f} KiB)")

    # superseded: split files under data/, and the eval split that broke the train schema
    for stale in ("data/train.jsonl", "data/eval.jsonl", "eval.jsonl"):
        try:
            api.delete_file(
                stale, repo_id=REPO_ID, repo_type="dataset", commit_message=f"Remove {stale}"
            )
            print(f"removed {stale} from {REPO_ID}")
        except Exception as exc:  # already gone
            print(f"skip {stale}: {type(exc).__name__}")

    who = api.whoami(token=token)
    print(f"dataset ready: https://huggingface.co/datasets/{REPO_ID} (as {who['name']})")
    print(f"eval set ready: https://huggingface.co/datasets/{EVAL_REPO_ID}")


if __name__ == "__main__":
    sys.exit(main())
