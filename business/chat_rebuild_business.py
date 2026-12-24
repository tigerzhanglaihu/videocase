"""Rebuild a conversation from OCR JSON for two screenshot folders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from loguru import logger

from utils.chat_summary_rebuilder import rebuild_chat_messages
from utils.chat_frame import read_image
from utils.ocr_frame import ocr_frame
from utils.ocr_long_chat import ocr_long_pic
from utils.updown_check import calculate_chat_ui_bounds
from utils.frame_sort import frame_file_sort_key

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _image_paths(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise NotADirectoryError(f"图片文件夹不存在: {folder}")
    return sorted(
        (path for path in folder.iterdir()
         if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS),
        key=frame_file_sort_key,
    )


def _to_rebuild_record(record: dict[str, Any], source_index: int, path: Path) -> dict[str, Any]:
    messages = []
    for item in record.get("messages", []):
        if not isinstance(item, dict):
            continue
        sender = item.get("speaker_role") or item.get("sender") or "unknown"
        text = item.get("text") or item.get("content") or ""
        position = item.get("position")
        bbox = item.get("bbox")
        if bbox is None and position and len(position) == 4:
            bbox = list(position)
        messages.append({
            **item,
            "speaker_role": item.get("speaker_role") or ("self" if sender == "我" else "other"),
            "text": text,
            "bbox": bbox,
            "sender": sender,
            "content": text,
            "message_time": item.get("message_time") or item.get("timestamp"),
            "timestamp": item.get("message_time") or item.get("timestamp") or "",
        })
    source = record.get("source") if isinstance(record.get("source"), dict) else {}
    return {
        **record,
        "messages": messages,
        "source": {"file_name": path.name, "frame_index": source_index,
                   "timestamp_seconds": record.get("timestamp_seconds",
                                                    source.get("timestamp_seconds"))},
    }


def _fingerprint(message: dict[str, Any]) -> tuple[str, str]:
    text = re.sub(r"\s+", "", str(message.get("text") or message.get("content") or ""))
    return str(message.get("speaker_role") or message.get("sender") or "unknown"), text


def _anchor_score(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> int:
    """Count the strongest consecutive, ordered message anchor shared by two groups."""
    a = [_fingerprint(message) for message in left if _fingerprint(message)[1]]
    b = [_fingerprint(message) for message in right if _fingerprint(message)[1]]
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            count = 0
            while i + count < len(a) and j + count < len(b) and a[i + count] == b[j + count]:
                count += 1
            best = max(best, count)
    return best


def _group_messages(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [message for record in records for message in record.get("messages", [])]


def _merge_groups(
    main: list[list[dict[str, Any]]], secondary: list[dict[str, Any]], scroll_type: str,
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]], list[dict[str, Any]]]:
    debug: list[dict[str, Any]] = []
    used_secondary: set[int] = set()
    # First pass: assign each secondary screenshot to at most one main group.
    for secondary_index, record in enumerate(secondary):
        candidates = [(_anchor_score(_group_messages(group), record["messages"]), index)
                     for index, group in enumerate(main)]
        score, group_index = max(candidates, default=(0, -1))
        if score >= 2:
            main[group_index].append(record)
            used_secondary.add(secondary_index)
            debug.append({"phase": "main_match", "secondary": record["source"]["file_name"],
                          "main_group": group_index, "consecutive_anchor_count": score})
        else:
            debug.append({"phase": "unmatched", "secondary": record["source"]["file_name"],
                          "consecutive_anchor_count": score})

    # Second pass: repeatedly merge remaining compatible groups.
    groups = [*main, *[[record] for index, record in enumerate(secondary)
                        if index not in used_secondary]]
    changed = True
    while changed:
        changed = False
        for left_index in range(len(groups)):
            if changed:
                break
            for right_index in range(left_index + 1, len(groups)):
                score = _anchor_score(_group_messages(groups[left_index]),
                                      _group_messages(groups[right_index]))
                if score < 2:
                    continue
                groups[left_index].extend(groups.pop(right_index))
                debug.append({"phase": "group_match", "left_group": left_index,
                              "right_group": right_index, "consecutive_anchor_count": score})
                changed = True
                break

    for group in groups:
        group.sort(key=lambda item: int(item["source"]["frame_index"]))
    return groups, secondary, debug


def rebuild_chat_ocr(
    main_image_path: str,
    secondary_folder: str,
    scroll_type: str = "up",
    output_json: str | None = None,
    debugflag: bool = False,
) -> dict[str, Any]:
    """OCR two screenshot folders once and reconstruct their chat messages."""
    if scroll_type not in {"up", "down"}:
        raise ValueError("scroll_type 仅支持 'up' 或 'down'")
    main_folder = Path(main_image_path)
    second_folder = Path(secondary_folder)
    main_paths = _image_paths(main_folder)
    second_paths = _image_paths(second_folder)
    if not main_paths or not second_paths:
        raise ValueError("主图片文件夹和次图片文件夹都必须至少包含一张图片")

    # 目录顺序不决定图片类型，拼接器生成的 merged_long_* 已去掉标题栏和输入栏。
    def is_merged(path: Path) -> bool:
        return re.fullmatch(r"merged_long_\d+", path.stem, re.IGNORECASE) is not None

    first_frame = next((p for p in main_paths + second_paths if not is_merged(p)), None)
    recipient = None
    top_margin_ratio = bottom_margin_ratio = 0.0
    if first_frame is not None:
        bounds = calculate_chat_ui_bounds(read_image(first_frame), with_recipient=True)
        recipient = bounds["recipient"]
        top_margin_ratio = bounds["top_ratio"]
        bottom_margin_ratio = bounds["bottom_ratio"]
    logger.info("聊天重建开始: main_images={} secondary_images={} scroll_type={}",
                len(main_paths), len(second_paths), scroll_type)
    records_by_folder: list[list[dict[str, Any]]] = [[], []]
    debug_records: list[dict[str, Any]] = []
    for folder_index, paths in enumerate((main_paths, second_paths)):
        for path in paths:
            frame_index = len(debug_records)
            if is_merged(path):
                raw = ocr_long_pic(path, recipient=recipient, debug=debugflag)
            else:
                raw = ocr_frame(
                    path, recipient=recipient, platform="GENERIC",
                    top_margin_ratio=top_margin_ratio,
                    bottom_margin_ratio=bottom_margin_ratio, debug=debugflag,
                )
            record = _to_rebuild_record(raw, frame_index, path)
            records_by_folder[folder_index].append(record)
            debug_records.append(record)

    main_groups = [[record] for record in records_by_folder[0]]
    groups, _, match_debug = _merge_groups(main_groups, records_by_folder[1], scroll_type)
    # Keep the screenshots as separate OCR observations for adjacent-message deduplication.
    final_messages = rebuild_chat_messages([record for group in groups for record in group])

    result = {"message_count": len(final_messages), "messages": final_messages}
    destination = Path(output_json) if output_json else main_folder / "chat_result.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    debug_path = destination.with_name(f"{destination.stem}.debug.json")
    debug_payload = {
        "ocr_frames": debug_records,
        "matches": match_debug,
        "groups": [[item["source"]["file_name"] for item in group] for group in groups],
        "conversation": final_messages,
    }
    debug_path.write_text(json.dumps(debug_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("聊天重建完成: messages={} output={} debug={}",
                len(final_messages), destination, debug_path)
    return result

if __name__ == "__main__":
    rebuild_chat_ocr(
        main_image_path=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\keyframes_reverse",
        secondary_folder=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\long_images",
        scroll_type="up",
        output_json=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\result.json",
        debugflag=True,
    )
