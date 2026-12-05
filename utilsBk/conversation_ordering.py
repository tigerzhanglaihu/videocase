"""Two-stage conversation ordering by recognized message time and frame context."""

from __future__ import annotations

from statistics import median
from typing import Any

from utils.message_time import DAY_WRAP_MINUTES, parse_day_offset, parse_visible_time

DAY_MINUTES = 1440


def _resolve_day_offsets(messages: list[dict[str, Any]], minutes: dict[int, float],
                         labels: dict[int, int]) -> dict[int, int]:
    """Assign day offsets without inventing dates.

    Explicit relative labels (昨天/今天) win. Other timed messages inherit the
    day of the previous message in content order; a backward jump of more than
    ``DAY_WRAP_MINUTES`` inside one aligned position segment is a midnight
    rollover. Messages outside a position segment keep the plain clock value.
    """
    offsets: dict[int, int] = dict(labels)
    segments: dict[int, list[int]] = {}
    for index in minutes:
        message = messages[index]
        segment = message.get("position_segment")
        global_y = message.get("global_y")
        if segment is None or global_y is None:
            continue
        segments.setdefault(segment, []).append(index)
    for indexes in segments.values():
        indexes.sort(key=lambda index: float(messages[index]["global_y"]))
        day: int | None = None
        previous_minute: float | None = None
        for index in indexes:
            minute = minutes[index]
            if index in labels:
                day = labels[index]
            elif day is None:
                day = 0
            elif previous_minute is not None and minute < previous_minute - DAY_WRAP_MINUTES:
                day += 1
            offsets.setdefault(index, day)
            previous_minute = minute
    return offsets


def order_tracks(tracks: list[dict[str, Any]], frame_orders: list[list[int]],
                 canonical_messages: list[dict[str, Any]]) -> tuple[list[int], list[dict[str, Any]]]:
    """Order recognized times first, then place unknowns using same-frame anchors.

    Recognized clock values are promoted to absolute minutes with an inferred
    day offset so a conversation crossing midnight is not reordered. Video
    timestamps are used only as the final fallback for records without enough
    message-time or same-frame spatial evidence.
    """
    minutes: dict[int, float] = {}
    labels: dict[int, int] = {}
    for index, message in enumerate(canonical_messages):
        if message.get("time_status") != "RECOGNIZED":
            continue
        parsed = parse_visible_time(message.get("message_time"))
        if not parsed or parsed.get("minute_of_day") is None:
            continue
        minutes[index] = float(parsed["minute_of_day"])
        label = parse_day_offset(message.get("date_context"))
        if label is None:
            label = parse_day_offset(parsed.get("date_context"))
        if label is not None:
            labels[index] = label

    days = _resolve_day_offsets(canonical_messages, minutes, labels)
    timed_values: dict[int, float] = {
        index: minute + DAY_MINUTES * days.get(index, 0)
        for index, minute in minutes.items()
    }

    diagnostics: list[dict[str, Any]] = []
    segment_first_seen: dict[int, float] = {}
    for message in canonical_messages:
        segment = message.get("position_segment")
        if segment is None:
            continue
        first_seen = float(message.get("first_seen") or 0.0)
        segment_first_seen[segment] = min(segment_first_seen.get(segment, first_seen), first_seen)

    sort_values: dict[int, tuple[int, float, int, float, float]] = {}
    for index, message in enumerate(canonical_messages):
        if index in timed_values:
            sort_values[index] = (0, timed_values[index], 0, 0.0, 0.0)
            message["order_basis"] = "recognized_message_time"
            message["order_confidence"] = "high"
            continue

        anchors: list[float] = []
        conflicting_anchor = False
        # Look at every frame containing this message and use its nearest timed
        # predecessor/successor to infer only a relative insertion point.
        for frame_order in frame_orders:
            if index not in frame_order:
                continue
            local_pos = frame_order.index(index)
            previous_timed = next((timed_values[track_id] for track_id in reversed(frame_order[:local_pos])
                                   if track_id in timed_values), None)
            next_timed = next((timed_values[track_id] for track_id in frame_order[local_pos + 1:]
                               if track_id in timed_values), None)
            if previous_timed is not None and next_timed is not None:
                if previous_timed <= next_timed:
                    anchors.append((previous_timed + next_timed) / 2.0)
                else:
                    conflicting_anchor = True
            elif previous_timed is not None:
                anchors.append(previous_timed + 0.001)
            elif next_timed is not None:
                anchors.append(next_timed - 0.001)

        if anchors and not conflicting_anchor and max(anchors) - min(anchors) <= 120:
            anchor = float(median(anchors))
            sort_values[index] = (0, anchor, 0, 0.0, 0.0)
            message["order_basis"] = "same_frame_timed_neighbors"
            message["order_confidence"] = "medium"
            message["order_anchors_minutes"] = [round(min(anchors), 3), round(max(anchors), 3)]
        else:
            first_seen = float(message.get("first_seen") or 0.0)
            global_y = message.get("global_y")
            segment = message.get("position_segment")
            if global_y is not None and segment is not None:
                # Within one aligned coordinate segment, chat order follows
                # content position even when the UI did not expose send times.
                sort_values[index] = (
                    1, segment_first_seen.get(segment, first_seen), 0,
                    float(global_y), first_seen,
                )
                message["order_basis"] = "global_y_within_position_segment"
                message["order_confidence"] = "medium"
            else:
                sort_values[index] = (1, first_seen, 1, 0.0, first_seen)
                message["order_basis"] = "video_frame_fallback"
                message["order_confidence"] = "low"
                reason = "conflicting_same_frame_time_anchors" if conflicting_anchor else "no_reliable_time_anchor"
                diagnostics.append({"message_track": index, "reason": reason})

    order = sorted(range(len(tracks)), key=lambda index: (
        *sort_values[index],
        float(message_screen_y(canonical_messages[index])),
        float(canonical_messages[index].get("first_seen") or 0.0),
    ))
    return order, diagnostics


def message_screen_y(message: dict[str, Any]) -> float:
    if "global_y" in message:
        return float(message["global_y"])
    records = message.get("source_observations") or [{}]
    box = records[0].get("bbox") or [0, 0, 0, 0]
    return float(box[1]) if len(box) > 1 else 0.0
