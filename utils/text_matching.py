"""Text normalization, similarity, and OCR-version selection for reconstruction."""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).casefold()


def text_similarity(left: Any, right: Any) -> float:
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    shorter, longer = sorted((a, b), key=len)
    if len(shorter) >= 2 and shorter in longer:
        return len(shorter) / len(longer)
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def is_compatible_text(left: Any, right: Any) -> bool:
    a, b = normalize_text(left), normalize_text(right)
    if min(len(a), len(b)) >= 2 and (a in b or b in a):
        return len(min(a, b, key=len)) / max(len(a), len(b)) >= 0.40
    return text_similarity(a, b) >= 0.82


def select_best_text(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Prefer the most repeated OCR variant; keep confidence and length as tie-breakers."""
    if not observations:
        return {}
    variant_counts = Counter(normalize_text(item.get("text", "")) for item in observations)
    return max(observations, key=lambda item: (
        variant_counts[normalize_text(item.get("text", ""))],
        float(item.get("confidence") or 0.0),
        len(normalize_text(item.get("text", ""))),
    ))
