"""Associate visible chat time separators with following messages."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any


_CLOCK = r"(?P<hour>\d{1,2})\s*[:：]\s*(?P<minute>\d{2})"
_TIME_ONLY_RE = re.compile(rf"^{_CLOCK}$")
_ISO_DATE_TIME_RE = re.compile(
    rf"^(?P<year>\d{{4}})[-/.](?P<month>\d{{1,2}})[-/.](?P<day>\d{{1,2}})\s+{_CLOCK}$"
)
_CN_DATE_TIME_RE = re.compile(
    rf"^(?P<year>\d{{4}})\s*年\s*(?P<month>\d{{1,2}})\s*月\s*"
    rf"(?P<day>\d{{1,2}})\s*[日号]?\s*{_CLOCK}$"
)
_EN_DATE_TIME_RE = re.compile(
    rf"^(?P<month>[A-Za-z]+)\s*(?P<day>\d{{1,2}}),?\s*"
    rf"(?P<year>\d{{4}})\s*{_CLOCK}$",
    re.IGNORECASE,
)
_SLASH_MONTH_DAY_RE = re.compile(rf"^(?P<month>\d{{1,2}})/(?P<day>\d{{1,2}}?)\s*{_CLOCK}$")
_CN_MONTH_DAY_RE = re.compile(
    rf"^(?P<month>\d{{1,2}})\s*月\s*(?P<day>\d{{1,2}})\s*日?\s*{_CLOCK}$"
)
_RELATIVE_DATE_TIME_RE = re.compile(
    rf"^(?P<relative>today|yesterday|今天|今日|昨天)\s*{_CLOCK}$",
    re.IGNORECASE,
)


def _clock_values(match: re.Match[str]) -> tuple[int, int] | None:
    hour, minute = int(match.group("hour")), int(match.group("minute"))
    if hour > 23 or minute > 59:
        return None
    return hour, minute


def _full_timestamp(year: int, month: int, day: int, hour: int, minute: int) -> str | None:
    try:
        value = datetime(year, month, day, hour, minute)
    except ValueError:
        return None
    return value.strftime("%Y-%m-%d %H:%M")


def _month_day_is_valid(month: int, day: int) -> bool:
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return False
    # The reference year is applied afterward to validate leap days exactly.
    return not (month == 2 and day > 29) and not (month in {4, 6, 9, 11} and day > 30)


def _parse_time_anchor(
    raw_value: Any,
    reference_date: date | None = None,
) -> dict[str, Any] | None:
    if not isinstance(raw_value, str):
        return None
    raw = raw_value.strip()
    if not raw:
        return None
    reference_date = reference_date or date.today()

    for pattern in (_ISO_DATE_TIME_RE, _CN_DATE_TIME_RE):
        match = pattern.fullmatch(raw)
        if match:
            clock = _clock_values(match)
            if clock is None:
                return None
            timestamp = _full_timestamp(
                int(match.group("year")), int(match.group("month")),
                int(match.group("day")), *clock,
            )
            if timestamp is None:
                return None
            return {"raw": raw, "timestamp": timestamp, "precision": "minute"}

    match = _EN_DATE_TIME_RE.fullmatch(raw)
    if match:
        clock = _clock_values(match)
        if clock is None:
            return None
        month_day_year = f"{match.group('month')} {int(match.group('day'))} {match.group('year')}"
        parsed_date = None
        for date_format in ("%b %d %Y", "%B %d %Y"):
            try:
                parsed_date = datetime.strptime(month_day_year, date_format).date()
                break
            except ValueError:
                continue
        if parsed_date is None:
            return None
        timestamp = _full_timestamp(parsed_date.year, parsed_date.month, parsed_date.day, *clock)
        if timestamp is None:
            return None
        return {"raw": raw, "timestamp": timestamp, "precision": "minute"}

    for pattern in (_SLASH_MONTH_DAY_RE, _CN_MONTH_DAY_RE):
        match = pattern.fullmatch(raw)
        if match:
            clock = _clock_values(match)
            month, day = int(match.group("month")), int(match.group("day"))
            if clock is None or not _month_day_is_valid(month, day):
                return None
            timestamp = _full_timestamp(reference_date.year, month, day, *clock)
            if timestamp is None:
                return None
            return {"raw": raw, "timestamp": timestamp, "precision": "minute"}

    match = _RELATIVE_DATE_TIME_RE.fullmatch(raw)
    if match:
        clock = _clock_values(match)
        if clock is None:
            return None
        relative = match.group("relative").casefold()
        target_date = (
            reference_date - timedelta(days=1)
            if relative in {"yesterday", "昨天"}
            else reference_date
        )
        timestamp = _full_timestamp(
            target_date.year, target_date.month, target_date.day, *clock,
        )
        if timestamp is None:
            return None
        return {"raw": raw, "timestamp": timestamp, "precision": "minute"}

    match = _TIME_ONLY_RE.fullmatch(raw)
    if match:
        clock = _clock_values(match)
        if clock is None:
            return None
        timestamp = _full_timestamp(
            reference_date.year, reference_date.month, reference_date.day, *clock,
        )
        if timestamp is None:
            return None
        return {"raw": raw, "timestamp": timestamp, "precision": "minute"}

    return None


def correct_message_timestamps(
    events: list[dict[str, Any]],
    reference_date: date | None = None,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """Associate explicit screenshot time separators with subsequent messages.

    Each event must include ``screenshot_id`` and have ``type`` equal to
    ``"time"`` or ``"message"``. Time separators are never inferred from
    message text or message timestamp fields. A screenshot change resets the
    active anchor; unsupported time text is ignored.
    """
    corrected: list[dict[str, Any]] = []
    initial_screenshot = object()
    active_screenshot: Any = initial_screenshot
    active_anchor: dict[str, Any] | None = None
    next_message_is_explicit = False

    for event_index, event in enumerate(events):
        if not isinstance(event, dict):
            raise TypeError(f"events[{event_index}] must be a dictionary")
        if "screenshot_id" not in event or event["screenshot_id"] is None or event["screenshot_id"] == "":
            raise ValueError(f"events[{event_index}] must include a non-empty screenshot_id")
        event_type = event.get("type")
        if event_type not in {"time", "message"}:
            raise ValueError(f"events[{event_index}].type must be 'time' or 'message'")

        screenshot_id = event["screenshot_id"]
        if screenshot_id != active_screenshot:
            previous_screenshot = (
                None if active_screenshot is initial_screenshot else active_screenshot
            )
            previous_anchor = active_anchor.get("raw") if active_anchor else None
            active_screenshot = screenshot_id
            active_anchor = None
            next_message_is_explicit = False
            if debug:
                print(
                    f"[TIME BOUNDARY] previous_screenshot={previous_screenshot!r} "
                    f"new_screenshot={screenshot_id!r} "
                    f"reset_prev_anchor={previous_anchor!r} -> current_anchor=None"
                )

        if event_type == "time":
            parsed_anchor = _parse_time_anchor(
                event.get("text"), reference_date=reference_date,
            )
            if parsed_anchor is not None:
                active_anchor = parsed_anchor
                next_message_is_explicit = True
                if debug:
                    print(
                        f"[TIME EVENT] screenshot={screenshot_id!r} type=time "
                        f"raw={event.get('text')!r} anchor={parsed_anchor!r}"
                    )
            elif debug:
                print(
                    f"[TIME EVENT] screenshot={screenshot_id!r} type=time "
                    f"raw={event.get('text')!r} result=ignored_unparsed"
                )
            continue

        message = dict(event)
        message["timestamp_raw"] = event.get("timestamp_raw", event.get("timestamp"))
        if active_anchor is None:
            message.update({
                "timestamp": None,
                "time_anchor": None,
                "time_precision": "unknown",
                "time_source": "unknown",
            })
        else:
            message.update({
                "timestamp": active_anchor["timestamp"],
                "time_anchor": active_anchor["raw"],
                "time_precision": active_anchor["precision"],
                "time_source": "explicit" if next_message_is_explicit else "inherited",
            })
            next_message_is_explicit = False
        if debug:
            print(
                f"[TIME EVENT] screenshot={screenshot_id!r} type=message "
                f"content={str(message.get('content') or '')[:120]!r} "
                f"timestamp={message['timestamp']!r} "
                f"anchor={message['time_anchor']!r} source={message['time_source']!r}"
            )
        corrected.append(message)

    return corrected




