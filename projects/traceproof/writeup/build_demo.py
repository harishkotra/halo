"""Build writeup/demo.html from the real model outputs.

    python projects/traceproof/writeup/build_demo.py \
        --data ~/.cache/huggingface/hub/datasets--harishkotra--traceproof-eval/snapshots/*/eval.jsonl \
        --base /tmp/evalout2/eval/base.preds.jsonl \
        --tuned /tmp/evalout2/eval/trained.preds.jsonl

The demo shows, for every held-out trace, the trace itself, the receipt the base model wrote and
the receipt the adapter wrote, with each claim marked against the trace-derived facts. No model
runs in the browser: these are the generations the benchmark scored.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from task.schema import parse_receipt  # noqa: E402
from task.score import score_receipt  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def claims_with_verdicts(receipt: dict | None, facts: dict, event_ids: set[str]) -> list[dict]:
    if not receipt:
        return []
    out = []
    for claim in receipt.get("claims", []):
        if not isinstance(claim, dict):
            continue
        key = claim.get("key")
        value = claim.get("value")
        cited = [e for e in claim.get("evidence", []) if isinstance(e, str)]
        truth = facts.get(key)
        if truth is None:
            status = "invented"
            detail = "no such key in the schema"
        elif truth["value"] != value:
            status = "wrong"
            detail = f"trace says {truth['value']!r}"
        else:
            support = set(truth["evidence"])
            hit = [c for c in cited if c in support]
            if not cited:
                status, detail = "unsupported", "no citation"
            elif len(hit) == len(cited):
                status, detail = "ok", "cited events support it"
            else:
                status = "weak"
                detail = f"{len(hit)}/{len(cited)} of the cited events support it"
        out.append(
            {
                "key": key,
                "value": value,
                "cited": cited,
                "status": status,
                "detail": detail,
                "unknown": [c for c in cited if c not in event_ids],
            }
        )
    return out


def side(row: dict, text: str, event_ids: set[str]) -> dict:
    receipt, err = parse_receipt(text)
    metrics = score_receipt(receipt, row["facts"], event_ids)
    holds = receipt is not None and isinstance(receipt.get("claims"), list)
    return {
        "raw": text.strip(),
        "parse_error": err,
        "shape_ok": holds,
        "top_keys": list(receipt) if receipt is not None else [],
        "metrics": metrics,
        "claims": claims_with_verdicts(receipt, row["facts"], event_ids),
    }


def build(data: str, base: str, tuned: str) -> str:
    rows = load_jsonl(data)
    base_out = {r["trace_id"]: r["output"] for r in load_jsonl(base)}
    tuned_out = {r["trace_id"]: r["output"] for r in load_jsonl(tuned)}

    traces = []
    for row in rows:
        event_ids = {e["id"] for e in row["events"]}
        traces.append(
            {
                "id": row["trace_id"],
                "task": row.get("task", ""),
                "events": row["events"],
                "facts": row["facts"],
                "reference": row["receipt"],
                "base": side(row, base_out[row["trace_id"]], event_ids),
                "tuned": side(row, tuned_out[row["trace_id"]], event_ids),
            }
        )

    payload = json.dumps(traces, ensure_ascii=False, separators=(",", ":"))
    template = (HERE / "demo_template.html").read_text(encoding="utf-8")
    return template.replace("__DATA__", payload.replace("</", "<\\/"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--out", default=str(HERE / "demo.html"))
    args = ap.parse_args()
    html_out = build(args.data, args.base, args.tuned)
    Path(args.out).write_text(html_out, encoding="utf-8")
    print(f"wrote {args.out} ({len(html_out)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
