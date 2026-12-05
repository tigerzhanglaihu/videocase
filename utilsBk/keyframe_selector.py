"""Select a conservative OCR subset and suggest frames for weak alignments."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def select_keyframes(
    analyses: list[dict[str, Any]],
    *,
    max_gap_samples: int = 10,
    motion_fraction: float = 0.28,
) -> dict[str, Any]:
    """Keep endpoints, direction changes, uncertain transitions and useful motion.

    Uncertain image matches are always retained. This is a prioritization layer;
    it does not replace text-based alignment or mark any message position.
    """
    if max_gap_samples < 1:
        raise ValueError("max_gap_samples must be positive.")
    if not 0 < motion_fraction <= 1:
        raise ValueError("motion_fraction must be in (0, 1].")
    if not analyses:
        return {"selected_indices": [], "reasons": {}}

    first_index = int(analyses[0]["frame_index"])
    selected = [first_index]
    reasons: dict[int, list[str]] = {first_index: ["first_frame"]}
    accumulated_motion = 0.0
    previous_direction: str | None = None

    last_kept_position = 0
    for position, item in enumerate(analyses[1:], start=1):
        frame_index = int(item["frame_index"])
        transition = item.get("transition") or {}
        direction = str(transition.get("direction") or "unknown")
        keep_reasons: list[str] = []
        gap = position - last_kept_position
        resolved = bool(transition.get("resolved", False))
        change_ratio = float(transition.get("change_ratio") or 0.0)
        displacement = transition.get("displacement_y")

        if not resolved:
            keep_reasons.append("uncertain_visual_match")
            accumulated_motion = 0.0
        elif direction in {"content_up", "content_down"}:
            if previous_direction is not None and direction != previous_direction:
                keep_reasons.append("scroll_direction_change")
                accumulated_motion = 0.0
            if displacement is not None:
                accumulated_motion += abs(float(displacement))
            previous_direction = direction
            viewport_height = max(1, int(item.get("height") or 1))
            if accumulated_motion >= viewport_height * motion_fraction:
                keep_reasons.append("cumulative_scroll")
                accumulated_motion = 0.0
        elif not transition.get("duplicate") and change_ratio >= 0.012:
            keep_reasons.append("stationary_content_change")

        if gap >= max_gap_samples:
            keep_reasons.append("maximum_sample_gap")

        if keep_reasons:
            selected.append(frame_index)
            reasons[frame_index] = keep_reasons
            last_kept_position = position

    final_index = int(analyses[-1]["frame_index"])
    if selected[-1] != final_index:
        selected.append(final_index)
        reasons[final_index] = ["last_frame"]
    return {
        "selected_indices": selected,
        "reasons": {index: reasons[index] for index in selected},
    }


def choose_supplement_frames(
    available_indices: Iterable[int],
    selected_indices: Iterable[int],
    uncertain_indices: Iterable[int],
) -> list[int]:
    """Pick midpoint samples inside unresolved selected-frame intervals."""
    available = sorted({int(index) for index in available_indices})
    selected = sorted({int(index) for index in selected_indices})
    selected_set = set(selected)
    supplements: set[int] = set()
    for uncertain in sorted({int(index) for index in uncertain_indices}):
        previous = max((index for index in selected if index < uncertain), default=None)
        if previous is None:
            continue
        candidates = [index for index in available
                      if previous < index < uncertain and index not in selected_set]
        if not candidates:
            continue
        midpoint = (previous + uncertain) / 2.0
        supplements.add(min(candidates, key=lambda index: (abs(index - midpoint), index)))
    return sorted(supplements)
