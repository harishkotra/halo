"""Build the trajectory archive for the submission.

    python projects/traceproof/scripts/build_trajectories.py

Reads this project's agent session out of the local Hermes state database, redacts anything
that looks like a credential or a phone number, and writes trajectories.tar.gz. The archive
holds what the agent did, in order: every message, tool call and tool result.

Nothing here touches the network. Upload the tarball to a public Hugging Face repository
yourself, then put that URL in `trajectories` in competition/submission.yaml.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

PATTERNS = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{20,}"), "[REDACTED_SK_TOKEN]"),
    (re.compile(r"xai-[A-Za-z0-9]{20,}"), "[REDACTED_XAI_TOKEN]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{20,}"), "[REDACTED_MODAL_TOKEN]"),
    (re.compile(r"(?i)\b(?:api[_-]?key|secret|password|token)\b\s*[:=]\s*[\"']?[A-Za-z0-9_\-\.]{16,}"), "[REDACTED_SECRET]"),
    (re.compile(r"\+91\d{10}"), "[REDACTED_PHONE]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-_\.]{20,}"), "Bearer [REDACTED]"),
]


def redact(text: str | None, hits: dict[str, int]) -> str | None:
    if not text:
        return text
    for pattern, replacement in PATTERNS:
        text, n = pattern.subn(replacement, text)
        if n:
            hits[replacement] = hits.get(replacement, 0) + n
    return text


def build(db_path: Path, session_id: str, out_dir: Path) -> tuple[Path, int, dict[str, int]]:
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    rows = db.execute(
        """select role, tool_name, tool_call_id, content, tool_calls, timestamp, reasoning
           from messages where session_id = ? order by timestamp, id""",
        (session_id,),
    ).fetchall()

    hits: dict[str, int] = {}
    work = out_dir / "trajectories"
    work.mkdir(parents=True, exist_ok=True)
    target = work / f"hermes-{session_id}.jsonl"
    written = 0
    with target.open("w", encoding="utf-8") as fh:
        for row in rows:
            record = {
                "role": row["role"],
                "tool": row["tool_name"],
                "tool_call_id": row["tool_call_id"],
                "content": redact(row["content"], hits),
                "tool_calls": redact(row["tool_calls"], hits),
                "reasoning": redact(row["reasoning"], hits),
                "timestamp": row["timestamp"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    archive = out_dir / "trajectories.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(target, arcname=f"trajectories/{target.name}")
    return archive, written, hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path.home() / ".hermes" / "state.db"))
    ap.add_argument("--session", default="20261129_192713_4e899a53")
    ap.add_argument("--out", default="/tmp/traceproof-trajectories")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive, written, hits = build(Path(args.db), args.session, out_dir)
    size = archive.stat().st_size
    print(f"{written} messages -> {archive} ({size/1024:.0f} KB)")
    if hits:
        print("redacted:", ", ".join(f"{k} x{v}" for k, v in sorted(hits.items())))
    else:
        print("redacted: nothing matched")
    if size > 10 * 1024 * 1024:
        print("over 10 MB: upload it to the Hub instead of committing it", file=sys.stderr)


if __name__ == "__main__":
    main()
