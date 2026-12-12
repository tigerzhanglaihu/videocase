"""Three-stage normalization, entity matching, and fusion for video OCR."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from difflib import SequenceMatcher
from typing import Any

from utils.message_time_correction import correct_message_timestamps


_TIME_FIELDS = ("timestamp_raw", "timestamp", "time_anchor", "time_precision", "time_source")
_UNKNOWN_SENDERS = {"", "unknown", "未识别", "未知"}
_SENDER_SENTENCE_PUNCTUATION = set("，。！？；：、,.!?;:")


def resolve_message_timestamp(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve timestamp observations without choosing arbitrarily on conflict."""
    valid = [
        item for item in observations
        if item.get("timestamp") and item.get("time_source") != "unknown"
    ]
    values = sorted({str(item["timestamp"]) for item in valid})
    if not values:
        return {
            "timestamp": None,
            "time_status": "UNKNOWN",
            "time_source": "unknown",
            "time_anchor": None,
            "time_precision": "unknown",
            "conflicting_timestamps": [],
        }
    if len(values) > 1 or any(item.get("time_status") == "CONFLICT" for item in observations):
        conflicts = sorted(set(values).union(*(
            set(map(str, item.get("conflicting_timestamps") or []))
            for item in observations
        )))
        return {
            "timestamp": None,
            "time_status": "CONFLICT",
            "time_source": "conflict",
            "time_anchor": None,
            "time_precision": "unknown",
            "conflicting_timestamps": conflicts,
        }

    timestamp = values[0]
    matching = [item for item in valid if str(item["timestamp"]) == timestamp]
    selected = next((item for item in matching if item.get("time_source") == "explicit"), matching[0])
    statuses = {str(item.get("time_status") or "").upper() for item in matching}
    status = "INHERITED" if statuses == {"INHERITED"} else "RECOGNIZED"
    return {
        "timestamp": timestamp,
        "time_status": status,
        "time_source": selected.get("time_source") or status.casefold(),
        "time_anchor": selected.get("time_anchor"),
        "time_precision": selected.get("time_precision") or "unknown",
        "conflicting_timestamps": [],
    }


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
    compact = re.sub(r"\s+", "", str(value or "")).casefold()
    return "".join(char for char in compact if not unicodedata.category(char).startswith("P"))


def _is_sender_identity(value: Any) -> bool:
    sender = str(value or "").strip()
    if not sender or sender.casefold() in _UNKNOWN_SENDERS | {"none", "null"}:
        return False
    return len(sender) <= 12 and not any(char in sender for char in _SENDER_SENTENCE_PUNCTUATION)


def _message_text_variants(message: dict[str, Any]) -> set[str]:
    sender = _normalized_text(message.get("sender"))
    content = _normalized_text(message.get("content"))
    variants = {content} if content else set()
    if sender and content and not _is_sender_identity(message.get("sender")):
        variants.add(sender + content)
    return variants


def _senders_compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_sender = str(left.get("sender") or "").strip()
    right_sender = str(right.get("sender") or "").strip()
    if left_sender == right_sender:
        return True
    return not _is_sender_identity(left_sender) or not _is_sender_identity(right_sender)


def _source_frame_key(message: dict[str, Any]) -> tuple[str, Any]:
    frame_index = message.get("frame_index")
    if frame_index is not None:
        try:
            return "frame", int(frame_index)
        except (TypeError, ValueError):
            pass
    source_file = str(message.get("source_file") or "")
    if source_file:
        return "file", source_file
    return "record", int(message.get("record_id") or 0)


def _source_observation_unit(message: dict[str, Any]) -> tuple[int, tuple[str, Any]]:
    """Keep distinct messages from one source frame in the same OCR record apart."""
    return int(message["record_id"]), _source_frame_key(message)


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
                "time_status": (
                    "UNKNOWN" if not item.get("timestamp") or item.get("time_source") == "unknown"
                    else "INHERITED" if item.get("time_source") == "inherited"
                    else "RECOGNIZED"
                ),
                "conflicting_timestamps": raw.get("conflicting_timestamps", []),
            })
    return normalized


def match_message_entities(
    observations: list[dict[str, Any]],
    similarity_threshold: float = 0.88,
) -> list[list[int]]:
    """Match observations conservatively; sender and raw time are supporting evidence."""
    parent = list(range(len(observations)))
    source_units: dict[int, set[tuple[int, tuple[str, Any]]]] = {
        i: {_source_observation_unit(item)} for i, item in enumerate(observations)
    }

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    candidates: list[tuple[float, int, int]] = []
    for left_index, left in enumerate(observations):
        left_texts = _message_text_variants(left)
        if not left_texts:
            continue
        for right_index in range(left_index + 1, len(observations)):
            right = observations[right_index]
            if _source_observation_unit(left) == _source_observation_unit(right):
                continue
            if left.get("msg_type") != right.get("msg_type") or not _senders_compatible(left, right):
                continue
            right_texts = _message_text_variants(right)
            if not right_texts:
                continue
            similarity = max(
                SequenceMatcher(None, left_text, right_text).ratio()
                for left_text in left_texts for right_text in right_texts
            )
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
        if left_root == right_root or source_units[left_root] & source_units[right_root]:
            continue
        parent[right_root] = left_root
        source_units[left_root].update(source_units[right_root])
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
        sender_candidates = [item for item in items if _is_sender_identity(item.get("sender"))]
        def sender_quality(item: dict[str, Any]) -> tuple[int, float, bool]:
            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            return (
            sum(1 for other in items if other.get("sender") == item.get("sender")),
            confidence,
            item.get("sequence_role") == "secondary",
            )

        sender_item = max(sender_candidates, key=sender_quality, default=None)
        if sender_item is None:
            sender_item = preferred
        content_item = next((item for item in items if item.get("sequence_role") == "secondary" and item.get("content")), None)
        def content_candidate(item: dict[str, Any]) -> str:
            content = str(item.get("content") or "").strip()
            sender = str(item.get("sender") or "").strip()
            if content and sender and not _is_sender_identity(sender):
                return f"{sender}{content}"
            return content

        def content_quality(item: dict[str, Any]) -> tuple[int, float, bool]:
            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            return len(content_candidate(item)), confidence, item.get("sequence_role") == "secondary"

        content_item = max(items, key=content_quality, default=content_item)
        time_result = resolve_message_timestamp(items)
        sources = [{key: item.get(key) for key in (
            "record_id", "message_index", "sequence_role", "source_file", "ocr_source_file",
            "frame_index", "timestamp_seconds", "direction", "position", "timestamp_raw",
            "time_source", "time_status", "time_anchor", "time_precision",
            "conflicting_timestamps",
        )} for item in items]
        messages.append({
            "sender": sender_item.get("sender") or "未识别",
            **time_result,
            "timestamp_raw": preferred.get("timestamp_raw"),
            "content": content_candidate(content_item), "msg_type": content_item.get("msg_type") or "text",
            "position": preferred.get("position"), "source_file": preferred.get("source_file", ""),
            "ocr_source_file": preferred.get("ocr_source_file", ""),
            "frame_index": preferred.get("frame_index"),
            "timestamp_seconds": preferred.get("timestamp_seconds"),
            "sequence_role": preferred.get("sequence_role"), "direction": preferred.get("direction"),
            "sources": sources,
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

    def message_sequence_key(message_index: int) -> tuple:
        group = groups[message_index]
        primary = [item for item in group if observations[item].get("sequence_role") != "secondary"]
        candidates = primary or group
        return min(
            (observation_source_key(item) for item in candidates),
            default=(float("inf"),),
        )

    ordered_indices = sorted(range(len(messages)), key=message_sequence_key)
    messages = [messages[index] for index in ordered_indices]
    for sequence_index, message in enumerate(messages):
        message["sequence_index"] = sequence_index
    return messages
