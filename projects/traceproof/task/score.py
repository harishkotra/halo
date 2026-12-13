"""Scoring: how good is a receipt, given the facts derived from the trace.

Every number here is verifiable from the trace and the receipt alone. No judge
model is involved, so scores are reproducible and cannot be talked around.
"""

from __future__ import annotations

from typing import Any

from .schema import validate_receipt

# Component weights of the composite score. They sum to 1.0.
W_RECALL = 0.60
W_CITATION = 0.30
W_SCHEMA = 0.10
# Each invented fact (a value no event supports) costs this much of the total.
HALLUCINATION_PENALTY = 0.10


def score_receipt(receipt: dict | None, facts: dict[str, dict[str, Any]], event_ids: set[str]) -> dict:
    """Return the metric dict for one receipt."""
    if receipt is None:
        return {
            "schema_valid": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "citation_precision": 0.0,
            "hallucinated": 0,
            "score": 0.0,
        }

    errors = validate_receipt(receipt, event_ids)
    schema_valid = 0.0 if errors else 1.0
    claims = receipt.get("claims") if isinstance(receipt.get("claims"), list) else []

    matched = 0
    claimed_keys = 0
    hallucinated = 0
    citation_scores: list[float] = []

    for claim in claims:
        if not isinstance(claim, dict):
            continue
        key = claim.get("key")
        value = claim.get("value")
        evidence = claim.get("evidence") if isinstance(claim.get("evidence"), list) else []
        claimed_keys += 1
        truth = facts.get(key)
        if truth is None or truth["value"] != value:
            hallucinated += 1
            continue
        matched += 1
        support = set(truth["evidence"])
        cited = {e for e in evidence if isinstance(e, str)}
        citation_scores.append(len(cited & support) / len(cited) if cited else 0.0)

    recall = matched / len(facts) if facts else 0.0
    precision = matched / claimed_keys if claimed_keys else 0.0
    citation_precision = sum(citation_scores) / len(citation_scores) if citation_scores else 0.0

    score = W_RECALL * recall + W_CITATION * citation_precision + W_SCHEMA * schema_valid
    score = max(0.0, score - HALLUCINATION_PENALTY * hallucinated)

    return {
        "schema_valid": schema_valid,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "citation_precision": round(citation_precision, 4),
        "hallucinated": hallucinated,
        "score": round(score, 4),
    }


def aggregate(rows: list[dict]) -> dict:
    """Average every metric over rows, and add the headline numbers."""
    if not rows:
        return {}
    keys = ("schema_valid", "recall", "precision", "citation_precision", "score")
    out = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
    out["n"] = len(rows)
    out["hallucinated_total"] = sum(r["hallucinated"] for r in rows)
    out["perfect"] = sum(1 for r in rows if r["score"] >= 0.999)
    return out
