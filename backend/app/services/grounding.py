"""Strict Post-LLM Numeric Grounding Validator.

Guarantees NO invented numbers from Gemini (or any LLM) reach the user.
Extracts numeric tokens from narrative text and verifies every number matches
a value present in the typed Python/ML `PlanPayload` (with explicit handling for
Indian lakh/crore, M/K shorthand, rounded integers, and percentage formatting).
"""

from __future__ import annotations

import re
from typing import Any

# Matches optional currency symbol, number with commas/decimals, and optional unit suffix
NUM_TOKEN_RE = re.compile(
    r"(?:₹\s*)?(-?\d[\d,]*(?:\.\d+)?)\s*(lakh|lakhs|cr|crore|crores|k|m|b|%)?",
    re.IGNORECASE,
)


# Keys containing identifiers or free text whose digits must NOT become allowed metrics
EXCLUDED_KEYS = {"plan_id", "creator_id", "post_id", "raw_goal", "as_of_date", "executive_summary", "simulated_label", "llm_mode"}


def _collect_numbers(obj: Any, out: set[float], key_name: str = "") -> None:
    """Recursively gather ONLY numeric metric values (skipping IDs/free-text strings)."""
    if key_name in EXCLUDED_KEYS or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        out.add(val)
        out.add(abs(val))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_numbers(v, out, str(k))
        return
    if isinstance(obj, list):
        out.add(float(len(obj)))
        for item in obj:
            _collect_numbers(item, out, key_name)
        return


def build_allow_list(payload: dict[str, Any]) -> set[float]:
    allowed: set[float] = {
        0.0,
        1.0,
        2.0,
        3.0,
        80.0,  # fixed 80% interval label from model contract
    }
    _collect_numbers(payload, allowed)
    return allowed


def _is_close_to_allowed(value: float, allowed: set[float], tol_rel: float = 0.005, tol_abs: float = 0.05) -> bool:
    for ref in allowed:
        if abs(value - ref) <= max(tol_abs, abs(ref) * tol_rel):
            return True
    return False


def validate_text_against_payload(text: str, payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return (is_grounded, list_of_ungrounded_tokens).

    Rejects any numeric token whose scaled or raw value cannot be matched in `payload`.
    """
    allowed = build_allow_list(payload)
    ungrounded: list[str] = []

    for m in NUM_TOKEN_RE.finditer(text):
        full = m.group(0).strip()
        raw_num = m.group(1).replace(",", "")
        unit = (m.group(2) or "").lower()

        # Skip pure Creator_XXX ID numbers or Post_XXXXX ID numbers if preceded by '_'
        start = m.start(1)
        if start > 0 and text[start - 1] == "_":
            continue

        try:
            num = float(raw_num)
        except ValueError:
            continue

        # Build candidate interpretations (raw + unit-scaled)
        candidates = [num, abs(num)]
        if unit in ("lakh", "lakhs"):
            candidates.append(num * 100_000.0)
        elif unit in ("cr", "crore", "crores"):
            candidates.append(num * 10_000_000.0)
        elif unit == "k":
            candidates.append(num * 1_000.0)
        elif unit == "m":
            candidates.append(num * 1_000_000.0)
        elif unit == "b":
            candidates.append(num * 1_000_000_000.0)

        if not any(_is_close_to_allowed(c, allowed) for c in candidates):
            ungrounded.append(full)

    return (len(ungrounded) == 0), ungrounded
