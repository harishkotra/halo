"""Launch the TraceProof SFT run on Hugging Face Jobs with the Halo image.

    python projects/traceproof/scripts/run_sft_job.py --dry-run
    python projects/traceproof/scripts/run_sft_job.py

Needs huggingface_hub >= 1.8.0 and a token with job.write + repo.write
(`pip install -U "huggingface_hub>=1.8.0"` inside a venv).

The job runs the image's Halo 1.3.0, not this checkout: code and configs travel in as
a mounted directory, the dataset comes from the Hub, and checkpoints land in a bucket
volume so they survive the container.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJ = Path(__file__).resolve().parents[1]
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET = "harishkotra/halo-runs"
CONFIG = "/workspace/projects/traceproof/configs/traceproof-sft.yaml"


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--flavor", default="h200", help="h200, h200x2, h200x4, h200x8, rtx-pro-6000")
    ap.add_argument("--timeout", default="3h")
    ap.add_argument("--max-steps", default="-1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    command = ["halo", "launch", "sft", CONFIG, "-n", "1", f"--max_steps={args.max_steps}"]

    if args.dry_run:
        print("image:  ", IMAGE)
        print("flavor: ", args.flavor)
        print("bucket: ", f"hf://buckets/{BUCKET} -> /outputs")
        print("workdir:", ROOT)
        print("command:", " ".join(command))
        return

    token = load_token()

    try:
        from huggingface_hub import Volume, run_job
    except ImportError:
        raise SystemExit('needs huggingface_hub>=1.8.0: pip install -U "huggingface_hub>=1.8.0"')

    job = run_job(
        image=IMAGE,
        command=command,
        flavor=args.flavor,
        timeout=args.timeout,
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source=BUCKET, mount_path="/outputs"),
        ],
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )
    print(f"job id: {job.id}")
    print(f"logs:   https://huggingface.co/jobs/{BUCKET.split('/')[0]}/{job.id}")


if __name__ == "__main__":
    sys.exit(main())
