"""Fill unknown chat timestamps from the nearest preceding recognized time."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


_FULL_TIMESTAMP = re.compile(
    r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?$"
)
_UNKNOWN_TIME_LABELS = {"", "none", "null", "unknown", "未找到上下文时间"}


def _is_full_timestamp(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.strip()
    if not _FULL_TIMESTAMP.fullmatch(normalized):
        return False
    try:
        datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def complete_message_timestamps(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Forward-fill unknown message timestamps in their existing order."""
    if any(not isinstance(message, dict) for message in messages):
        raise ValueError("Every item in messages must be an object")

    latest_timestamp: str | None = None
    for message in messages:
        status = str(message.get("time_status") or "").upper()
        timestamp = message.get("timestamp")

        if status == "CONFLICT":
            continue
        if status == "RECOGNIZED":
            if _is_full_timestamp(timestamp):
                latest_timestamp = timestamp
            continue

        normalized_timestamp = (
            timestamp.strip().casefold()
            if isinstance(timestamp, str)
            else ""
        )
        is_unknown = (
            status == "UNKNOWN"
            or normalized_timestamp in _UNKNOWN_TIME_LABELS
            or "未找到" in normalized_timestamp
        )
        if is_unknown and latest_timestamp is not None:
            message["timestamp"] = latest_timestamp
            message["time_status"] = "RECOGNIZED"
            message["time_source"] = "inherited"

    return messages


def complete_chat_summary_timestamps(
    input_json: str | Path,
    output_json: str | Path | None = None,
) -> Path:
    """Write a sibling JSON with unknown message times forward-filled.

    The existing message order is authoritative. Only recognized full
    timestamps become anchors; video sampling timestamps are never consulted.
    """
    source_path = Path(input_json).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Input JSON does not exist: {source_path}")

    target_path = (
        Path(output_json).expanduser().resolve()
        if output_json is not None
        else source_path.with_name("chat_summary_timestamp_completed.json")
    )
    if target_path == source_path:
        raise ValueError("Output JSON cannot overwrite the input JSON")

    with source_path.open("r", encoding="utf-8") as input_file:
        payload = json.load(input_file)
    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object")
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Input JSON must contain a messages array")
    complete_message_timestamps(messages)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")

    return target_path
