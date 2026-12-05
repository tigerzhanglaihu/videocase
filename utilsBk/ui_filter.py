"""Identify repeated fixed status-bar OCR noise without altering raw observations."""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from typing import Any


_CLOCK_TEXT = re.compile(r"^(?:\d{1,2}:\d{2}|\d{1,2}：\d{2})$")


def filter_fixed_ui_observations(observations: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Return a reconstruction-only copy with persistent top-band clocks removed.

    A clock is treated as fixed UI only when the same text stays near the same
    top-screen coordinates in at least three different sampled frames.
    """
    candidates: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    for frame_pos, observation in enumerate(observations):
        height, _ = _frame_size(observation)
        if height <= 0:
            continue
        for message_pos, message in enumerate(observation.get("messages", [])):
            text = re.sub(r"\s+", "", str(message.get("text", "")))
            box = message.get("bbox") or []
            if (not _CLOCK_TEXT.fullmatch(text) or len(box) != 4
                    or float(box[1]) + float(box[3]) > height * 0.06):
                continue
            candidates[text].append((frame_pos, float(box[0]), float(box[1]),
                                     float(box[2]), float(box[3])))

    fixed_texts: set[str] = set()
    for text, records in candidates.items():
        if len({record[0] for record in records}) < 3:
            continue
        if (max(record[1] for record in records) - min(record[1] for record in records) <= 14
                and max(record[2] for record in records) - min(record[2] for record in records) <= 8):
            fixed_texts.add(text)

    filtered = copy.deepcopy(observations)
    removed = 0
    for observation in filtered:
        height, _ = _frame_size(observation)
        if height <= 0:
            continue
        kept_messages = []
        for message in observation.get("messages", []):
            text = re.sub(r"\s+", "", str(message.get("text", "")))
            box = message.get("bbox") or []
            is_top_clock = (len(box) == 4 and float(box[1]) + float(box[3]) <= height * 0.06
                            and text in fixed_texts and _CLOCK_TEXT.fullmatch(text))
            if is_top_clock:
                removed += 1
            else:
                kept_messages.append(message)
        observation["messages"] = kept_messages
        observation["texts"] = [
            line for line in observation.get("texts", [])
            if not (re.sub(r"\s+", "", str(line.get("text", ""))) in fixed_texts
                    and len(line.get("bbox") or []) == 4
                    and float(line["bbox"][1]) + float(line["bbox"][3]) <= height * 0.06
                    and _CLOCK_TEXT.fullmatch(re.sub(r"\s+", "", str(line.get("text", "")))))
        ]
    return filtered, removed


def _frame_size(observation: dict[str, Any]) -> tuple[float, float]:
    size = observation.get("frame_size") or {}
    if isinstance(size, dict):
        return float(size.get("height") or 0), float(size.get("width") or 0)
    if isinstance(size, (list, tuple)) and len(size) >= 2:
        return float(size[0]), float(size[1])
    return 0.0, 0.0
