"""Run the exact `run.command` from competition/submission.yaml, the way the judges do.

    modal run projects/traceproof/scripts/halo_modal_verify_run.py

No Hugging Face token, no Modal volume, no pre-filled cache: a public model is downloaded
anonymously from the Hub, the dataset too, and the trainer is told not to push anywhere.
This is the check that the published line reproduces the adapter on a machine that has only
the public Halo image and this repository.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

PROJ = Path(__file__).resolve().parents[1]

# The command as published in submission.yaml and SUBMISSION.md, verbatim.
RUN_COMMAND = (
    "halo launch sft projects/traceproof/configs/traceproof-sft.yaml -n 1 -- "
    "--output_dir=/outputs/traceproof-sft --push_to_hub=false --report_to=none"
)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "TMPDIR": "/tmp/work",
        }
    )
    .add_local_dir(str(PROJ), remote_path="/workspace/projects/traceproof")
)

app = modal.App("traceproof-verify-run")


@app.function(image=image, gpu="H100", timeout=2 * 3600)
def verify() -> int:
    Path("/tmp/work").mkdir(parents=True, exist_ok=True)
    Path("/outputs").mkdir(parents=True, exist_ok=True)
    print("running:", RUN_COMMAND, flush=True)
    rc = subprocess.run(RUN_COMMAND, shell=True, cwd="/workspace").returncode
    found = sorted(p.name for p in Path("/outputs/traceproof-sft").glob("*")) if Path("/outputs/traceproof-sft").exists() else []
    print(f"exit code {rc}; wrote {found}", flush=True)
    return rc


@app.local_entrypoint()
def main() -> None:
    rc = verify.remote()
    if rc != 0:
        raise SystemExit(rc)
    print("the published run.command succeeds on a token-free machine")


if __name__ == "__main__":
    sys.exit(main())
