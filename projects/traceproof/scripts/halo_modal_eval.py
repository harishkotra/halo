"""Score the base model and the TraceProof adapter with one command on Modal.

    modal run projects/traceproof/scripts/halo_modal_eval.py --gpu H100

Both runs go through projects/traceproof/eval/evaluate.py, the same file a laptop runs,
on the 80 held-out traces from harishkotra/traceproof-eval. Reports land on the
`halo-runs` volume under /eval and are printed at the end.

Prerequisites, once:
    modal setup
    modal secret create huggingface-secret --from-dotenv .env
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

PROJ = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EVAL_DATASET = "harishkotra/traceproof-eval"
EVAL_FILE = "eval.jsonl"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .add_local_dir(str(PROJ), "/eval/traceproof", copy=True)
    .env({"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("traceproof-eval")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def evaluate_model(model_id: str, tag: str) -> dict:
    from huggingface_hub import hf_hub_download

    for subdir in ("hf", "tmp", "eval"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    data = hf_hub_download(repo_id=EVAL_DATASET, repo_type="dataset", filename=EVAL_FILE)
    out = f"/mnt/halo/eval/{tag}.json"

    # exactly the published eval command: one model id, adapter or base, auto-detected
    cmd = [
        "python3",
        "/eval/traceproof/eval/evaluate.py",
        "--data",
        data,
        "--model",
        model_id,
        "--out",
        out,
        "--batch-size",
        "8",
    ]

    print("running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout[-8000:], flush=True)
    if proc.stdout.strip():
        print("stdout above", flush=True)
    print(proc.stderr[-4000:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"eval failed with exit code {proc.returncode}")

    volume.commit()
    summary = json.loads(Path(out).read_text(encoding="utf-8"))["summary"]
    summary["tag"] = tag
    return summary


@app.local_entrypoint()
def main(
    gpu: str = "H100",
    base_model: str = BASE_MODEL,
    adapter_model: str = "harishkotra/traceproof-qwen3-4b-lora",
) -> None:
    run = evaluate_model.with_options(gpu=gpu)
    base = run.remote(model_id=base_model, tag="base")
    print("BASE   ", json.dumps(base), flush=True)
    tuned = run.remote(model_id=adapter_model, tag="trained")
    print("TRAINED", json.dumps(tuned), flush=True)

    print("\n---- comparison ----", flush=True)
    for key in ("schema_valid", "recall", "precision", "citation_precision", "score", "hallucinated_total"):
        print(f"{key:20s} base={base.get(key)}  trained={tuned.get(key)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
