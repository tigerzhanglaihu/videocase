"""Three-stage normalization, entity matching, and fusion for video OCR."""

from __future__ import annotations

import re
from datetime import date, datetime
from difflib import SequenceMatcher
from statistics import median
from typing import Any

from utils.message_time_correction import correct_message_timestamps
from utils.timestamp_json_completion import complete_message_timestamps


_TIME_FIELDS = ("timestamp_raw", "timestamp", "time_anchor", "time_precision", "time_source")
_UNKNOWN_SENDERS = {"", "unknown", "未识别", "未知"}


def correct_ocr_record_timestamps(
    records: list[dict[str, Any]],
    reference_date: date | None = None,
    debug: bool = False,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Apply each OCR image's own time separators to its message observations."""
    events: list[dict[str, Any]] = []
    for image_index, record in enumerate(records):
        source = record.get("source") if isinstance(record.get("source"), dict) else {}
        screenshot_id = source.get("file_name") or image_index
        for anchor_index, anchor in enumerate(record.get("time_separators") or []):
            if not isinstance(anchor, dict):
                continue
            position = anchor.get("position") or [0, 0, 0, 0]
            try:
                y = float(position[1])
            except (TypeError, ValueError, IndexError):
                y = float("inf")
            events.append({
                "type": "time", "screenshot_id": screenshot_id,
                "text": anchor.get("text"), "position": position,
                "_event_y": y, "_screenshot_order": image_index,
                "_event_order": anchor_index,
            })
        for message_index, raw in enumerate(record.get("messages") or []):
            if not isinstance(raw, dict):
                continue
            position = raw.get("position") or [0, 0, 0, 0]
            try:
                y = float(position[1])
            except (TypeError, ValueError, IndexError):
                y = float("inf")
            event = dict(raw)
            event.update({
                "type": "message", "screenshot_id": screenshot_id,
                "timestamp_raw": raw.get("timestamp_raw"),
                "_correction_source": (image_index, message_index),
                "_event_y": y, "_screenshot_order": image_index,
                "_event_order": message_index,
            })
            events.append(event)
    events.sort(key=lambda item: (
        item["_screenshot_order"], item["_event_y"],
        0 if item["type"] == "time" else 1, item["_event_order"],
    ))
    corrected = correct_message_timestamps(events, reference_date=reference_date, debug=debug)
    return {
        item["_correction_source"]: {field: item.get(field) for field in _TIME_FIELDS}
        for item in corrected
    }


def _position_y(position: Any) -> float | None:
    try:
        return float(position[1]) + float(position[3]) / 2
    except (TypeError, ValueError, IndexError):
        return None


def _normalized_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).strip()


def normalize_ocr_records(
    primary_records: list[dict[str, Any]],
    secondary_records: list[dict[str, Any]],
    source_mappings: dict[str, list[dict[str, Any]]] | None = None,
    reference_date: date | None = None,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """Standardize observations and map merged-image coordinates to source frames."""
    records = [*primary_records, *secondary_records]
    corrections = correct_ocr_record_timestamps(records, reference_date, debug)
    normalized: list[dict[str, Any]] = []
    source_mappings = source_mappings or {}
    for image_index, record in enumerate(records):
        source = record.get("source") if isinstance(record.get("source"), dict) else {}
        role = source.get("sequence_role") or ("primary" if image_index < len(primary_records) else "secondary")
        image_name = str(source.get("file_name") or "")
        mappings = source_mappings.get(image_name, [])
        for message_index, raw in enumerate(record.get("messages") or []):
            if not isinstance(raw, dict):
                continue
            content = str(raw.get("content") or raw.get("text") or "").strip()
            if not content:
                continue
            item = dict(raw)
            item_source_file = str(raw.get("source_file") or source.get("file_name") or image_name)
            position = raw.get("position")
            y = _position_y(position)
            map_entry = next((m for m in mappings if m.get("source_file") == item_source_file
                              and y is not None and float(m.get("y_start", 0)) <= y < float(m.get("y_end", 0))), None)
            if role == "primary" and map_entry is not None and y is not None:
                canvas_start = float(map_entry.get("y_start", 0))
                source_start = float(map_entry.get("source_y_start", 0))
                source_y = source_start + y - canvas_start
                if isinstance(position, (list, tuple)) and len(position) >= 4:
                    item["position"] = [position[0], source_y - float(position[3]) / 2,
                                         position[2], position[3]]
                y = source_y
            correction = corrections.get((image_index, message_index), {})
            item.update(correction)
            frame_index = raw.get("frame_index", source.get("frame_index"))
            seconds = raw.get("timestamp_seconds", source.get("timestamp_seconds"))
            normalized.append({
                "observation_id": len(normalized), "record_id": image_index,
                "message_index": message_index, "sequence_role": role,
                "source_file": item_source_file, "ocr_source_file": raw.get("ocr_source_file", image_name),
                "frame_index": frame_index, "timestamp_seconds": seconds,
                "direction": raw.get("direction", source.get("direction")),
                "position": item.get("position"), "source_y": y,
                "segment_id": image_name if role == "primary" else None,
                "sender": str(raw.get("sender") or "").strip(),
                "content": content, "msg_type": str(raw.get("msg_type") or "text").strip(),
                "confidence": raw.get("confidence", raw.get("ocr_confidence")),
                **{key: item.get(key) for key in _TIME_FIELDS},
                "time_status": "RECOGNIZED" if item.get("timestamp") and item.get("time_source") != "unknown" else "UNKNOWN",
            })
    return normalized


def match_message_entities(
    observations: list[dict[str, Any]],
    similarity_threshold: float = 0.88,
) -> list[list[int]]:
    """Match observations conservatively; sender and raw time are supporting evidence."""
    parent = list(range(len(observations)))
    records: dict[int, set[int]] = {i: {int(item["record_id"])} for i, item in enumerate(observations)}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    candidates: list[tuple[float, int, int]] = []
    for left_index, left in enumerate(observations):
        left_text = _normalized_text(left.get("content"))
        if not left_text:
            continue
        for right_index in range(left_index + 1, len(observations)):
            right = observations[right_index]
            if left["record_id"] == right["record_id"] or left.get("msg_type") != right.get("msg_type"):
                continue
            right_text = _normalized_text(right.get("content"))
            if not right_text:
                continue
            similarity = SequenceMatcher(None, left_text, right_text).ratio()
            if similarity < similarity_threshold:
                continue
            same_frame = left.get("source_file") == right.get("source_file")
            same_segment = left.get("segment_id") and left.get("segment_id") == right.get("segment_id")
            frame_distance = abs(int(left.get("frame_index") or 0) - int(right.get("frame_index") or 0))
            if not same_frame and not same_segment and frame_distance > 3:
                continue
            ly, ry = left.get("source_y"), right.get("source_y")
            y_score = 0.0
            if ly is not None and ry is not None:
                y_score = max(0.0, 1.0 - abs(float(ly) - float(ry)) / 220.0)
                if same_frame and abs(float(ly) - float(ry)) > 220:
                    continue
            sender_left, sender_right = str(left.get("sender") or "").casefold(), str(right.get("sender") or "").casefold()
            sender_score = 0.12 if sender_left == sender_right and sender_left not in _UNKNOWN_SENDERS else 0.0
            order_score = 0.04 / (1 + abs(int(left["message_index"]) - int(right["message_index"])))
            candidates.append((similarity + y_score * 0.12 + sender_score + order_score + (0.08 if same_frame else 0), left_index, right_index))
    candidates.sort(reverse=True)
    for _, left_index, right_index in candidates:
        left_root, right_root = find(left_index), find(right_index)
        if left_root == right_root or records[left_root] & records[right_root]:
            continue
        parent[right_root] = left_root
        records[left_root].update(records[right_root])
    groups: dict[int, list[int]] = {}
    for index in range(len(observations)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def fuse_message_entities(
    observations: list[dict[str, Any]],
    matches: list[list[int]],
) -> list[dict[str, Any]]:
    """Fuse matched observation fields while retaining all provenance and conflicts."""
    messages: list[dict[str, Any]] = []
    for group in matches:
        items = [observations[index] for index in group]
        items.sort(key=lambda item: (item.get("sequence_role") != "secondary", item.get("frame_index") or 0, item["record_id"], item["message_index"]))
        preferred = next((item for item in items if item.get("sequence_role") == "secondary"), items[0])
        sender_item = next((item for item in items if item.get("sequence_role") == "secondary" and item.get("sender", "").casefold() not in _UNKNOWN_SENDERS), None)
        if sender_item is None:
            sender_item = next((item for item in items if item.get("sender", "").casefold() not in _UNKNOWN_SENDERS), preferred)
        content_item = next((item for item in items if item.get("sequence_role") == "secondary" and item.get("content")), None)
        if content_item is None:
            def content_quality(item: dict[str, Any]) -> tuple[int, float]:
                try:
                    confidence = float(item.get("confidence") or 0)
                except (TypeError, ValueError):
                    confidence = 0.0
                return len(item.get("content", "")), confidence

            content_item = max(items, key=content_quality)
        timestamp_values = sorted({str(item["timestamp"]) for item in items if item.get("timestamp") and item.get("time_source") != "unknown"})
        explicit = [item for item in items if item.get("time_source") == "explicit" and item.get("timestamp")]
        inherited = [item for item in items if item.get("time_source") == "inherited" and item.get("timestamp")]
        time_candidates = explicit or inherited
        conflicts = timestamp_values if len(timestamp_values) > 1 else []
        selected_time = time_candidates[0] if time_candidates and not conflicts else None
        sources = [{key: item.get(key) for key in (
            "record_id", "message_index", "sequence_role", "source_file", "ocr_source_file",
            "frame_index", "timestamp_seconds", "direction", "position", "timestamp_raw",
        )} for item in items]
        messages.append({
            "sender": sender_item.get("sender") or "未识别",
            "timestamp": selected_time or "未找到上下文时间",
            "timestamp_raw": preferred.get("timestamp_raw"),
            "time_status": "CONFLICT" if conflicts else "RECOGNIZED" if selected_time else "UNKNOWN",
            "time_source": selected_time.get("time_source") if selected_time else ("conflict" if conflicts else "unknown"),
            "time_anchor": selected_time.get("time_anchor") if selected_time else None,
            "time_precision": selected_time.get("time_precision") if selected_time else "unknown",
            "content": content_item.get("content") or "", "msg_type": content_item.get("msg_type") or "text",
            "position": preferred.get("position"), "source_file": preferred.get("source_file", ""),
            "ocr_source_file": preferred.get("ocr_source_file", ""),
            "frame_index": preferred.get("frame_index"),
            "timestamp_seconds": preferred.get("timestamp_seconds"),
            "sequence_role": preferred.get("sequence_role"), "direction": preferred.get("direction"),
            "sources": sources,
            **({"conflicting_timestamps": conflicts} if conflicts else {}),
        })
    return messages


def reconcile_chat_messages(
    primary_records: list[dict[str, Any]],
    secondary_records: list[dict[str, Any]],
    source_mappings: dict[str, list[dict[str, Any]]] | None = None,
    reference_date: date | None = None,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """Run normalization, entity matching, and field fusion for video OCR."""
    observations = normalize_ocr_records(primary_records, secondary_records, source_mappings, reference_date, debug)
    groups = match_message_entities(observations)
    messages = fuse_message_entities(observations, groups)

    def timestamp_key(value: Any) -> tuple[int, str]:
        if not isinstance(value, str):
            return 1, str(value or "")
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return 1, value
        return 0, parsed.isoformat()

    def observation_source_key(observation_index: int) -> tuple:
        observation = observations[observation_index]
        frame_index = observation.get("frame_index")
        try:
            frame_number = int(frame_index)
        except (TypeError, ValueError):
            frame_number = float("inf")
        seconds = observation.get("timestamp_seconds")
        try:
            video_seconds = float(seconds)
        except (TypeError, ValueError):
            video_seconds = float("inf")
        y = observation.get("source_y")
        return (
            frame_number, video_seconds,
            float(y) if y is not None else float("inf"),
            int(observation["record_id"]), int(observation["message_index"]),
        )

    # Recognized chat timestamps define the timeline. Video frame order is not
    # used to reorder these anchors; it is only a last-resort context key below.
    known_indices = [
        index for index, message in enumerate(messages)
        if message.get("time_status") == "RECOGNIZED" and message.get("timestamp")
    ]
    known_indices.sort(key=lambda index: (
        timestamp_key(messages[index].get("timestamp")),
        min((observation_source_key(item) for item in groups[index]), default=(float("inf"),)),
    ))
    rank_by_message = {message_index: rank for rank, message_index in enumerate(known_indices)}
    observation_to_message = {
        observation_index: message_index
        for message_index, group in enumerate(groups)
        for observation_index in group
    }

    sequences_by_record: dict[int, list[int]] = {}
    for observation_index, observation in enumerate(observations):
        sequences_by_record.setdefault(int(observation["record_id"]), []).append(observation_index)
    for sequence in sequences_by_record.values():
        sequence.sort(key=lambda item: int(observations[item]["message_index"]))

    order_candidates: dict[int, list[float]] = {index: [] for index in range(len(messages))}
    for sequence in sequences_by_record.values():
        known_positions = [
            (position, rank_by_message[observation_to_message[observation_index]])
            for position, observation_index in enumerate(sequence)
            if observation_to_message[observation_index] in rank_by_message
        ]
        if not known_positions:
            continue

        # Place each unanchored run proportionally between its nearest known
        # messages in this screenshot/merged image, preserving local OCR order.
        boundaries = [(-1, known_positions[0][0], None, known_positions[0][1])]
        boundaries.extend(
            (left_position, right_position, left_rank, right_rank)
            for (left_position, left_rank), (right_position, right_rank)
            in zip(known_positions, known_positions[1:])
        )
        boundaries.append((known_positions[-1][0], len(sequence), known_positions[-1][1], None))
        for left_position, right_position, left_rank, right_rank in boundaries:
            if left_rank is not None and right_rank is not None and right_rank <= left_rank:
                # The screenshot's local order conflicts with trusted chat time;
                # do not let that observation overturn the timestamp anchors.
                continue
            run = [
                position for position in range(left_position + 1, right_position)
                if observation_to_message[sequence[position]] not in rank_by_message
            ]
            for offset, position in enumerate(run, start=1):
                message_index = observation_to_message[sequence[position]]
                if left_rank is not None and right_rank is not None:
                    rank = left_rank + (right_rank - left_rank) * offset / (len(run) + 1)
                elif right_rank is not None:
                    rank = right_rank - (len(run) - offset + 1)
                elif left_rank is not None:
                    rank = left_rank + offset
                else:
                    continue
                order_candidates[message_index].append(float(rank))

    # For messages with no local screenshot anchor, use the nearest known
    # source-frame context as weak evidence, never as the primary timeline.
    known_sources = sorted(
        (observation_source_key(observation_index), rank_by_message[message_index])
        for message_index, group in enumerate(groups)
        if message_index in rank_by_message
        for observation_index in group
    )
    for message_index, group in enumerate(groups):
        if message_index in rank_by_message or order_candidates[message_index]:
            continue
        for observation_index in group:
            source_key = observation_source_key(observation_index)
            previous = next((rank for key, rank in reversed(known_sources) if key < source_key), None)
            following = next((rank for key, rank in known_sources if key > source_key), None)
            if previous is not None and following is not None:
                order_candidates[message_index].append((previous + following) / 2.0)
            elif previous is not None:
                order_candidates[message_index].append(previous + 0.5)
            elif following is not None:
                order_candidates[message_index].append(following - 0.5)

    def message_source_key(message_index: int) -> tuple:
        return min((observation_source_key(item) for item in groups[message_index]),
                   default=(float("inf"),))

    order_position = {
        index: float(rank) for index, rank in rank_by_message.items()
    }
    for index in range(len(messages)):
        if index not in order_position:
            order_position[index] = (
                median(order_candidates[index]) if order_candidates[index]
                else float(len(known_indices))
            )
    ordered_indices = sorted(
        range(len(messages)),
        key=lambda index: (
            order_position[index],
            message_source_key(index),
            index,
        ),
    )
    messages = [messages[index] for index in ordered_indices]
    complete_message_timestamps(messages)
    return messages
