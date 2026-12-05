"""Parse visible chat-time labels and distinguish date separators from UI clocks."""

from __future__ import annotations

import re
from typing import Any


_CLOCK = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)")
_DATE_MARKER = re.compile(
    r"(?:\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*[日号]?|"
    r"\d{1,2}\s*月\s*\d{1,2}\s*[日号]?|"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}|"
    r"今天|昨天|前天|星期[一二三四五六日天]|周[一二三四五六日天])"
)
_DAYPART = re.compile(r"凌晨|早上|上午|中午|下午|晚上")
_DATE_SEPARATOR_TEXT = re.compile(
    r"^(?:(?:\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*[日号]?|"
    r"\d{1,2}\s*月\s*\d{1,2}\s*[日号]?|"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}|"
    r"今天|今日|昨天|前天|星期[一二三四五六日天]|周[一二三四五六日天])?)?"
    r"(?:凌晨|早上|上午|中午|下午|晚上)?\d{1,2}[:：]\d{2}$|"
    r"^(?:\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*[日号]?|"
    r"\d{1,2}\s*月\s*\d{1,2}\s*[日号]?|"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}|"
    r"今天|今日|昨天|前天|星期[一二三四五六日天]|周[一二三四五六日天])$")
_RELATIVE_DAYS = (("前天", -2), ("昨天", -1), ("今天", 0), ("今日", 0))
# A backward jump larger than this inside one aligned position segment is
# treated as a midnight rollover rather than a clock misread.
DAY_WRAP_MINUTES = 720


def parse_day_offset(value: Any) -> int | None:
    """Map a visible relative date label to a day offset.

    Absolute dates are deliberately ignored: the video exposes no calendar
    year, so anchoring "3月5日" to a real date would invent information.
    """
    normalized = re.sub(r"\s+", "", str(value or ""))
    if not normalized:
        return None
    for label, offset in _RELATIVE_DAYS:
        if label in normalized:
            return offset
    return None


def parse_visible_time(text: Any) -> dict[str, Any] | None:
    """Parse a visible time label without inventing a date or a missing time."""
    raw = re.sub(r"\s+", "", str(text or "")).replace("：", ":")
    clock = _CLOCK.search(raw)
    if not clock:
        return None
    hour, minute = int(clock.group(1)), int(clock.group(2))
    if hour > 23 or minute > 59:
        return None
    daypart = _DAYPART.search(raw)
    if daypart:
        label = daypart.group(0)
        if label in {"下午", "晚上"} and 1 <= hour <= 11:
            hour += 12
        elif label == "中午" and 1 <= hour <= 10:
            hour += 12
        elif label == "凌晨" and hour == 12:
            hour = 0
    date_match = _DATE_MARKER.search(raw)
    return {
        "raw": raw,
        "minute_of_day": hour * 60 + minute,
        "date_context": date_match.group(0) if date_match else None,
    }


def is_date_separator(text: Any, bbox: list[Any], frame_height: int,
                      frame_width: int | None = None) -> dict[str, Any] | None:
    """Recognize concise, centered chat date/time labels, excluding UI clocks."""
    normalized = re.sub(r"\s+", "", str(text or ""))
    normalized = normalized.strip("。.,，:：|·-—")
    if not normalized or not _DATE_SEPARATOR_TEXT.fullmatch(normalized):
        return None
    parsed = parse_visible_time(normalized)
    date_match = _DATE_MARKER.search(normalized)
    if parsed is None and date_match is None:
        return None
    if parsed is None:
        parsed = {"raw": normalized, "minute_of_day": None,
                  "date_context": date_match.group(0) if date_match else None}
    if len(bbox) != 4 or frame_height <= 0:
        return None
    x, y, width, height = (float(value) for value in bbox)
    if y + height <= frame_height * 0.07 or y >= frame_height * 0.90:
        return None
    if frame_width and frame_width > 0 and abs(x + width / 2 - frame_width / 2) > frame_width * 0.30:
        return None
    return parsed
