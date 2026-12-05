"""Estimate adjacent-frame vertical content movement from OCR geometry."""

from __future__ import annotations

import re
from statistics import median
from typing import Any


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).casefold()


def estimate_vertical_displacement(
    previous: dict[str, Any],
    current: dict[str, Any],
    min_matches: int = 2,
    max_x_delta: float = 24,
    max_width_delta: float = 30,
) -> dict[str, Any]:
    """Return current-minus-previous Y shift, or unresolved when evidence is weak.

    OCR boxes in this project use ``[x, y, width, height]`` coordinates.
    """
    candidates: list[float] = []
    used_current: set[int] = set()
    previous_lines = sorted(previous.get("texts", []), key=lambda item: item["bbox"][1])
    current_lines = current.get("texts", [])
    for old in previous_lines:
        old_box = old.get("bbox") or []
        if len(old_box) != 4:
            continue
        ox, oy, ow, _ = old_box
        old_text = _normalize(old.get("text", ""))
        if not old_text:
            continue
        matches = []
        for index, new in enumerate(current_lines):
            new_box = new.get("bbox") or []
            if index in used_current or len(new_box) != 4:
                continue
            nx, ny, nw, _ = new_box
            if (_normalize(new.get("text", "")) == old_text
                    and abs(float(ox) - float(nx)) <= max_x_delta
                    and abs(float(ow) - float(nw)) <= max_width_delta):
                matches.append((abs(float(oy) - float(ny)), index, float(ny) - float(oy)))
        if matches:
            _, index, delta = min(matches)
            used_current.add(index)
            candidates.append(delta)

    if len(candidates) < min_matches:
        return {"resolved": False, "displacement_y": None, "matches": len(candidates)}
    center = median(candidates)
    tolerance = max(8.0, abs(center) * 0.2)
    inliers = [value for value in candidates if abs(value - center) <= tolerance]
    if len(inliers) < min_matches:
        return {"resolved": False, "displacement_y": None, "matches": len(inliers)}
    return {"resolved": True, "displacement_y": median(inliers), "matches": len(inliers)}
