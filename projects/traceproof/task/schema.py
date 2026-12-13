"""TraceProof task contract: the closed fact vocabulary and receipt validation.

A receipt is what an auditor needs after an agent run: a small, machine-checkable
record of what actually happened, where every claim points at the trace events
that support it.

Receipt JSON (exactly this shape):

    {"claims": [{"key": "files_created", "value": 3, "evidence": ["e4", "e7"]}]}

Keys are closed: a key outside KEY_TYPES is a schema error. Values must match the
declared type. Evidence is a list of event ids from the trace.
"""

from __future__ import annotations

import json
from typing import Any

KEY_TYPES: dict[str, type] = {
    "files_created": int,
    "files_modified": int,
    "commands_run": int,
    "tests_passed": int,
    "tests_failed": int,
    "last_exit_code": int,
    "error_type": str,
    "last_http_status": int,
    "git_commits": int,
    "uncommitted_changes": bool,
    "risky_actions": int,
}

VALUE_DOMAIN: dict[str, set[Any]] = {
    "error_type": {"FileNotFoundError", "AssertionError", "SyntaxError", "PermissionError", "none"},
    "uncommitted_changes": {True, False},
}


def _type_ok(key: str, value: Any) -> bool:
    want = KEY_TYPES.get(key)
    if want is None:
        return False
    if want is bool:
        return isinstance(value, bool)
    if want is int:
        # Reject booleans masquerading as ints and reject floats.
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, str)


def parse_receipt(text: str) -> tuple[dict | None, str | None]:
    """Extract the first JSON object from model text. Returns (receipt, error)."""
    text = text.strip()
    start = text.find("{")
    if start < 0:
        return None, "no JSON object in output"
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = text[start : i + 1]
                break
    else:
        return None, "unbalanced braces"
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"
    if not isinstance(obj, dict):
        return None, "receipt is not an object"
    return obj, None


def validate_receipt(receipt: dict, event_ids: set[str]) -> list[str]:
    """Return a list of schema errors. Empty list means the receipt is valid."""
    errors: list[str] = []
    claims = receipt.get("claims")
    if not isinstance(claims, list):
        return ["claims must be a list"]
    seen: set[str] = set()
    for i, claim in enumerate(claims):
        where = f"claims[{i}]"
        if not isinstance(claim, dict):
            errors.append(f"{where} is not an object")
            continue
        key = claim.get("key")
        if key not in KEY_TYPES:
            errors.append(f"{where}.key {key!r} is outside the vocabulary")
            continue
        if key in seen:
            errors.append(f"{where}.key {key!r} is duplicated")
        seen.add(key)
        value = claim.get("value")
        if not _type_ok(key, value):
            errors.append(f"{where}.value has the wrong type for {key}")
        elif key in VALUE_DOMAIN and value not in VALUE_DOMAIN[key]:
            errors.append(f"{where}.value {value!r} is outside the domain of {key}")
        ev = claim.get("evidence")
        if not isinstance(ev, list) or not ev:
            errors.append(f"{where}.evidence must be a non-empty list")
        elif any(not isinstance(e, str) or e not in event_ids for e in ev):
            bad = [e for e in ev if not isinstance(e, str) or e not in event_ids]
            errors.append(f"{where}.evidence cites unknown events {bad}")
    return errors
