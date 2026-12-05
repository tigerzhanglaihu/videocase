from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from utils import ocr_Chat
from utils.chat_summary_rebuilder import rebuild_chat_messages
from utils.message_time_correction import correct_message_timestamps


_TIME_FIELDS = (
    "timestamp_raw", "timestamp", "time_anchor", "time_precision", "time_source",
)


def _time_corrections_by_source(
    records: list[dict[str, Any]],
    reference_date: date | None = None,
    debug: bool = False,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Associate each frame's separator anchors with its OCR message records."""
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
                "type": "time",
                "screenshot_id": screenshot_id,
                "text": anchor.get("text"),
                "position": position,
                "_event_y": y,
                "_screenshot_order": image_index,
                "_event_order": anchor_index,
            })

        for message_index, raw_message in enumerate(record.get("messages") or []):
            if not isinstance(raw_message, dict):
                continue
            position = raw_message.get("position") or [0, 0, 0, 0]
            try:
                y = float(position[1])
            except (TypeError, ValueError, IndexError):
                y = float("inf")
            event = dict(raw_message)
            event.update({
                "type": "message",
                "screenshot_id": screenshot_id,
                # Existing OCR timestamps were inherited from separators; they
                # are not message-owned raw timestamps and must not be reused.
                "timestamp_raw": raw_message.get("timestamp_raw"),
                "_correction_source": (image_index, message_index),
                "_event_y": y,
                "_screenshot_order": image_index,
                "_event_order": message_index,
            })
            events.append(event)

    events.sort(key=lambda event: (
        event["_screenshot_order"], event["_event_y"],
        0 if event["type"] == "time" else 1, event["_event_order"],
    ))
    if debug:
        for event in events:
            detail = event.get("text") if event["type"] == "time" else event.get("content")
            print(
                f"[TIME EVENT INPUT] screenshot={event['screenshot_id']!r} "
                f"type={event['type']!r} y={event['_event_y']!r} "
                f"text={str(detail or '')[:120]!r}"
            )
    corrected = correct_message_timestamps(
        events,
        reference_date=reference_date,
        debug=debug,
    )
    return {
        event["_correction_source"]: {field: event.get(field) for field in _TIME_FIELDS}
        for event in corrected
    }


def _apply_time_correction(
    message: dict[str, Any],
    corrections: dict[tuple[int, int], dict[str, Any]],
    debug: bool = False,
) -> None:
    """Choose a valid timestamp observation for a rebuilt multi-frame message."""
    observations = []
    source_keys = []
    for source in message.get("sources") or []:
        try:
            key = (int(source["source_image_index"]), int(source["source_index"]))
        except (KeyError, TypeError, ValueError):
            continue
        source_keys.append(key)
        correction = corrections.get(key)
        if correction is not None:
            observations.append(correction)
    if not observations:
        if debug:
            print(
                f"[TIME MERGE] content={str(message.get('content') or '')[:120]!r} "
                f"sources={source_keys!r} observations=[] result=no_observation"
            )
        return

    anchored = [
        item for item in observations
        if item.get("time_source") != "unknown" and item.get("timestamp")
    ]
    if not anchored:
        selected = {
            "timestamp_raw": None,
            "timestamp": None,
            "time_anchor": None,
            "time_precision": "unknown",
            "time_source": "unknown",
        }
    else:
        explicit = [item for item in anchored if item.get("time_source") == "explicit"]
        candidates = explicit or anchored
        selected = max(candidates, key=lambda item: str(item.get("timestamp") or ""))

    message.update(selected)
    message["time_status"] = (
        "RECOGNIZED" if message.get("time_source") != "unknown" else "UNKNOWN"
    )
    if debug:
        print(
            f"[TIME MERGE] content={str(message.get('content') or '')[:120]!r} "
            f"sources={source_keys!r} observations={observations!r} "
            f"selected=(timestamp={message.get('timestamp')!r}, "
            f"time_anchor={message.get('time_anchor')!r}, "
            f"time_source={message.get('time_source')!r})"
        )


def _apply_time_corrections_to_frames(
    records: list[dict[str, Any]],
    corrections: dict[tuple[int, int], dict[str, Any]],
) -> None:
    for image_index, record in enumerate(records):
        for message_index, message in enumerate(record.get("messages") or []):
            if not isinstance(message, dict):
                continue
            correction = corrections.get((image_index, message_index))
            if correction is not None:
                message.update(correction)


def merge_and_deduplicate_ocr_results(
    records: list[dict[str, Any]],
    window_size: int = 40,
    similarity_threshold: float = 0.88,
    debugflag: bool = False,
    reference_date: date | None = None,
) -> list[dict[str, Any]]:
    """
    合并相邻图片中的重复消息，并把相似度阈值传给受约束的 OCR 容错匹配。
    保留 window_size 参数以兼容已有调用方。
    """
    corrections = _time_corrections_by_source(
        records,
        reference_date=reference_date,
        debug=debugflag,
    )
    merged_messages = rebuild_chat_messages(records, similarity_threshold=similarity_threshold)
    for message in merged_messages:
        _apply_time_correction(message, corrections, debug=debugflag)
    if debugflag:
        print(f"OCR 去重完成：{len(records)} 张图片，保留 {len(merged_messages)} 条消息")
    return merged_messages


def load_and_merge_json_dir(
    json_dir: str | Path,
    debugflag: bool = False,
    reference_date: date | None = None,
) -> list[dict[str, Any]]:
    """从目录读取所有 JSON 文件并执行拼接与去重。"""
    dir_path = Path(json_dir)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"JSON 目录不存在: {dir_path}")

    records: list[dict[str, Any]] = []
    for path in sorted(dir_path.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                records.extend(data)
            elif isinstance(data, dict):
                # 支持读取单帧 OCR JSON，也支持读取 chat_know_main 生成的汇总 JSON。
                frames = data.get("frames")
                if isinstance(frames, list):
                    records.extend(item for item in frames if isinstance(item, dict))
                elif "source" in data and "messages" in data:
                    records.append(data)
    return merge_and_deduplicate_ocr_results(
        records, debugflag=debugflag, reference_date=reference_date,
    )


def chat_know_main(
    img_folder: str | Path,
    output_json: str | Path | None = None,
    reference_date: date | None = None,
    debugflag: bool = False,
    merged_image_path: str | Path | None = None,
    break_ys: list[int] | None = None,
) -> Path:
    """OCR screenshots and optionally use a merged long image for the conversation."""
    img_folder = Path(img_folder)
    # 常见图片后缀，按需增删
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    if not img_folder.is_dir():
        raise NotADirectoryError(f"图片目录不存在: {img_folder}")

    image_paths = sorted(
        (
            path
            for path in img_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in exts
            and not path.stem.lower().endswith("_debug")
        ),
        key=lambda path: path.name.lower(),
    )
    frame_records: list[dict[str, Any]] = []

    for img_path in image_paths:
        if debugflag:
            print(f"处理文件: {img_path.name}")
        result = ocr_Chat.parse_chat_paddle27(
            str(img_path),
            reference_date=reference_date,
            debug=debugflag,
        )
        if not isinstance(result, dict):
            raise TypeError(f"OCR 结果格式无效: {img_path.name}")
        frame_records.append(result)

    corrections = _time_corrections_by_source(
        frame_records,
        reference_date=reference_date,
        debug=debugflag,
    )
    merged_record: dict[str, Any] | None = None
    if merged_image_path is None:
        messages = rebuild_chat_messages(frame_records)
        for message in messages:
            _apply_time_correction(message, corrections, debug=debugflag)
    else:
        merged_record = ocr_Chat.parse_chat_paddle27(
            str(merged_image_path),
            reference_date=reference_date,
            debug=debugflag,
            break_ys=break_ys,
        )
        merged_record["break_ys"] = list(break_ys or [])
        messages = merged_record["messages"]
        source = merged_record.get("source") or {}
        for message in messages:
            message["source_file"] = source.get("file_name", "")
            message["frame_index"] = source.get("frame_index")
            message["timestamp_seconds"] = source.get("timestamp_seconds")
    if debugflag:
        print(f"OCR 去重完成：{len(frame_records)} 张图片，保留 {len(messages)} 条消息")
    _apply_time_corrections_to_frames(
        frame_records,
        corrections,
    )
    output_path = Path(output_json) if output_json is not None else img_folder / "chat_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frame_count": len(frame_records),
        "message_count": len(messages),
        "frames": frame_records,
        "messages": messages,
    }
    if merged_record is not None:
        payload["merged_long_image"] = {
            "source": merged_record.get("source"),
            "break_ys": merged_record.get("break_ys", []),
            "time_separators": merged_record.get("time_separators", []),
        }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return output_path


def print_conversation_json(json_path: str | Path) -> None:
    """Print a conversation JSON as ``[timestamp] sender: content`` lines."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as json_file:
        data = json.load(json_file)

    if not isinstance(data, dict):
        raise TypeError(f"对话 JSON 顶层必须是对象: {path}")
    if "conversation" in data:
        conversation = data["conversation"]
    elif "messages" in data:
        conversation = data["messages"]
    else:
        raise ValueError(f"JSON 中没有 conversation 或 messages 列表: {path}")
    if not isinstance(conversation, list):
        raise TypeError(f"conversation/messages 必须是列表: {path}")

    for index, message in enumerate(conversation):
        if not isinstance(message, dict):
            raise TypeError(f"第 {index} 条对话必须是对象: {path}")
        timestamp = message.get("timestamp") or ocr_Chat.FALLBACK_TIME_LABEL
        sender = message.get("sender") or "未识别"
        content = message.get("content") or ""
        print(f"[{timestamp}] {sender}: {content}")


if __name__ == "__main__":
    summary_path = chat_know_main(
        r"F:\video_ocr\artifacts\testocr",
        debugflag=True,
    )
    print("\n还原的聊天记录：")
    print_conversation_json(summary_path)
