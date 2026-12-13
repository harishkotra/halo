"""Train TraceProof SFT on Modal with the Halo Hopper image.

    modal run projects/traceproof/scripts/halo_modal_sft.py --gpu H100 --hub-model-id harishkotra/traceproof-qwen3-4b-lora

One GPU, the recipe in projects/traceproof/configs/traceproof-sft.yaml, the dataset at
harishkotra/traceproof-traces@train, and the adapter pushed to the Hub at the end.
Checkpoints also land on the `halo-runs` Modal volume and survive the container.

Prerequisites, once:
    pip install -U modal
    modal setup                                   # browser login, your account
    modal secret create huggingface-secret --from-dotenv .env
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

PROJ = Path(__file__).resolve().parents[1]
CONFIG = PROJ / "configs" / "traceproof-sft.yaml"
APP = "traceproof-sft"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App(APP)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train_sft(config_yaml: str, hub_model_id: str, max_steps: int = -1) -> int:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "configs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    cfg = Path("/mnt/halo/configs/traceproof-sft.yaml")
    cfg.write_text(config_yaml, encoding="utf-8")

    cmd = [
        "whitehalo",
        "launch",
        "sft",
        str(cfg),
        "--",
        "--output_dir=/mnt/halo/checkpoints/traceproof-sft",
        f"--push_to_hub=true",
        f"--hub_model_id={hub_model_id}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")

    print("running:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    print(f"exit code {rc}", flush=True)
    return rc


@app.local_entrypoint()
def main(gpu: str = "H100", hub_model_id: str = "harishkotra/traceproof-qwen3-4b-lora", max_steps: int = -1) -> None:
    rc = train_sft.with_options(gpu=gpu).remote(
        config_yaml=CONFIG.read_text(encoding="utf-8"),
        hub_model_id=hub_model_id,
        max_steps=max_steps,
    )
    if rc != 0:
        raise SystemExit(rc)
    print(f"adapter: https://huggingface.co/{hub_model_id}")


if __name__ == "__main__":
    sys.exit(main())
