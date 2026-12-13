"""Turn the corpus into SFT-ready conversations and push them to the Hub.

    python projects/traceproof/prepare_dataset.py --in data/train.jsonl --out data/train_sft.jsonl

Each row becomes one conversation: the same system+user prompt the eval sends, plus
the gold receipt as the assistant turn. Nothing is rewritten, so a model trained on
these rows is trained on receipts the scorer already gives 1.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build(inp: str, out: str) -> int:
    rows = 0
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(inp, encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            receipt = json.dumps(row["receipt"], separators=(",", ":"), sort_keys=True)
            messages = list(row["messages"]) + [{"role": "assistant", "content": receipt}]
            dst.write(json.dumps({"trace_id": row["trace_id"], "messages": messages}) + "\n")
            rows += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    n = build(args.inp, args.out)
    print(f"wrote {n} conversations to {args.out}")


if __name__ == "__main__":
    main()
