"""Score a model on TraceProof receipts. One command, same command for every model.

    python projects/traceproof/eval/evaluate.py                          # base model, eval set from the Hub
    python projects/traceproof/eval/evaluate.py --model harishkotra/traceproof-qwen3-4b-lora   # LoRA adapter, auto-detected
    python projects/traceproof/eval/evaluate.py --data data/eval.jsonl --model outputs/sft --adapter
    python projects/traceproof/eval/evaluate.py --data data/eval.jsonl --oracle
    python projects/traceproof/eval/evaluate.py --data data/eval.jsonl --predictions preds.jsonl

`--oracle` scores the gold receipts themselves: it is the sanity check that the
scorer can reach 1.0 on this data and that nothing in the harness is broken.

`--predictions` scores a file of {"trace_id": ..., "output": ...} rows, so a run
can be generated anywhere (a GPU job) and scored anywhere (a laptop).

`--model` takes a base model id or a LoRA adapter id: an adapter is recognised by
its adapter_config.json, and its base model is read from that file. Raw generations
are written next to `--out` as `<out>.preds.jsonl`, so every score can be re-scored
or read back without another GPU run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from task.schema import parse_receipt  # noqa: E402
from task.score import aggregate, score_receipt  # noqa: E402

DEFAULT_MAX_NEW_TOKENS = 320
DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EVAL_REPO = "harishkotra/traceproof-eval"
EVAL_FILE = "eval.jsonl"


def eval_data(path: str | None) -> str:
    """The held-out traces: the local file if given, else the public eval dataset."""
    if path:
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=EVAL_REPO, repo_type="dataset", filename=EVAL_FILE)


def is_adapter(model_id: str) -> bool:
    """True when the id points at a LoRA adapter rather than a full model."""
    if Path(model_id).is_dir():
        return (Path(model_id) / "adapter_config.json").exists()
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(model_id, "adapter_config.json")
        return True
    except Exception:
        return False


def resolve(model_id: str, adapter_flag: bool) -> tuple[str, str | None]:
    """Return (base model id, adapter id or None)."""
    if not adapter_flag and not is_adapter(model_id):
        return model_id, None
    from huggingface_hub import hf_hub_download

    cfg_path = (
        Path(model_id) / "adapter_config.json"
        if Path(model_id).is_dir()
        else Path(hf_hub_download(model_id, "adapter_config.json"))
    )
    base = json.loads(cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if not base:
        raise SystemExit(f"{model_id} has no base_model_name_or_path in adapter_config.json")
    return base, model_id



def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def generate(rows: list[dict], model_id: str, adapter: str | None, max_new_tokens: int, batch_size: int) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="bfloat16", device_map="cuda")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        print(f"loaded adapter {adapter} on {model_id}", file=sys.stderr)
    model.eval()

    outputs: list[str] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=6144).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        for row, seq in zip(batch, out):
            text = tokenizer.decode(seq[enc["input_ids"].shape[1] :], skip_special_tokens=True)
            outputs.append(text)
            print(json.dumps({"trace_id": row["trace_id"], "output": text}), file=sys.stderr)
    return outputs


def score_all(rows: list[dict], outputs: list[str], label: str) -> dict:
    detail = []
    for row, text in zip(rows, outputs):
        event_ids = {e["id"] for e in row["events"]}
        receipt, err = parse_receipt(text)
        metrics = score_receipt(receipt, row["facts"], event_ids)
        metrics["trace_id"] = row["trace_id"]
        metrics["parse_error"] = err
        detail.append(metrics)

    summary = aggregate(detail)
    summary["model"] = label
    return {"summary": summary, "detail": detail}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help=f"eval JSONL; default: {EVAL_REPO}/{EVAL_FILE} from the Hub")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="base model id or LoRA adapter id")
    ap.add_argument("--adapter", action="store_true", help="force adapter loading for --model")
    ap.add_argument("--oracle", action="store_true", help="score the gold receipts")
    ap.add_argument("--predictions", help="pre-generated outputs to score")
    ap.add_argument("--out", help="where to write the metrics JSON")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    rows = load_rows(eval_data(args.data))

    if args.oracle:
        outputs = [json.dumps(r["receipt"]) for r in rows]
        label = "oracle"
    elif args.predictions:
        preds = {r["trace_id"]: r["output"] for r in load_rows(args.predictions)}
        missing = [r["trace_id"] for r in rows if r["trace_id"] not in preds]
        if missing:
            raise SystemExit(f"{len(missing)} traces have no prediction, first: {missing[0]}")
        outputs = [preds[r["trace_id"]] for r in rows]
        label = args.predictions
    else:
        base, adapter = resolve(args.model, args.adapter)
        outputs = generate(rows, base, adapter, args.max_new_tokens, args.batch_size)
        label = args.model

    report = score_all(rows, outputs, label)
    text = json.dumps(report["summary"], indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        preds_path = Path(args.out).with_suffix(".preds.jsonl")
        with preds_path.open("w", encoding="utf-8") as fh:
            for row, text_out in zip(rows, outputs):
                fh.write(json.dumps({"trace_id": row["trace_id"], "output": text_out}) + "\n")
        print(f"wrote {args.out} and {preds_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
