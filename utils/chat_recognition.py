"""Standalone chat bubble detection, OCR, message grouping, and time extraction."""

from __future__ import annotations

import re
from functools import lru_cache
from statistics import mean
from typing import Any

import cv2
import numpy as np
from utils.message_time import is_date_separator


@lru_cache(maxsize=1)
def _ocr_engine():
    from paddleocr import PaddleOCR

    return PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)


def _overlap(a: list[int], b: list[int]) -> int:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def _merge_box(a: list[int], b: list[int]) -> list[int]:
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return [x1, y1, x2 - x1, y2 - y1]


def _is_control_or_grid_box(x: int, y: int, w: int, h: int, area: float,
                            img_w: int, img_h: int) -> bool:
    """Reject obvious control tiles and sliders from bubble candidates."""
    aspect_wh = w / max(h, 1)
    area_ratio = area / max(img_w * img_h, 1)
    if 0.72 <= aspect_wh <= 1.38 and area_ratio >= 0.025 and h >= img_h * 0.14:
        return True
    if aspect_wh < 0.45 and h > img_h * 0.14:
        return True
    if (y > img_h * 0.65 and area_ratio >= 0.03
            and 0.65 <= aspect_wh <= 1.50):
        return True
    return False


def _has_repeated_card_rows(bubbles: list[dict[str, Any]]) -> bool:
    """Spot repeated side-by-side tiles, which are unusual in a message stream."""
    boxes = [item["box"] for item in bubbles]
    row_centers: list[float] = []
    for box in boxes:
        x, y, w, h = box
        row_count = sum(
            1 for other in boxes
            if other is not box
            and abs((y + h / 2) - (other[1] + other[3] / 2)) <= 0.30 * min(h, other[3])
            and abs(w - other[2]) <= 0.35 * max(w, other[2])
            and abs(x - other[0]) > 0.75 * min(w, other[2])
        )
        if row_count >= 2:
            row_centers.append(y + h / 2)
    return len(row_centers) >= 3


def _side(box: list[int], image_width: int, color: str) -> str:
    x, _, width, _ = box
    center = x + width / 2
    left_gap, right_gap = x, max(0, image_width - x - width)
    if right_gap <= max(18, left_gap * 0.55) and center > image_width * 0.45:
        return "right"
    if left_gap <= max(18, right_gap * 0.55) and center < image_width * 0.55:
        return "left"
    if color == "green" and center > image_width * 0.45:
        return "right"
    if center < image_width * 0.48:
        return "left"
    if center > image_width * 0.52:
        return "right"
    return "center"


def _detect_bubbles(image: np.ndarray) -> list[dict[str, Any]]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {
        "green": cv2.inRange(hsv, np.array([35, 35, 45]), np.array([90, 255, 255])),
        "white": cv2.inRange(hsv, np.array([0, 0, 238]), np.array([180, 65, 255])),
    }
    found: list[dict[str, Any]] = []
    for color, mask in masks.items():
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (25, 13)))
        cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if _is_control_or_grid_box(x, y, w, h, area, width, height):
                continue
            if (y < height * 0.10 or y > height * 0.90 or w < 54 or h < 28
                    or w > width * 0.86 or h > height * 0.24 or area < 900
                    or area / max(1, w * h) < 0.28):
                continue
            if color == "white" and (y > height * 0.86 or (w > width * 0.55 and h < 34)):
                continue
            box = [int(x), int(y), int(w), int(h)]
            side = _side(box, width, color)
            if side == "center" and color != "white":
                continue
            candidate = {"box": box, "side": side, "color": color}
            duplicate = next((item for item in found if _overlap(box, item["box"]) >=
                              min(box[2] * box[3], item["box"][2] * item["box"][3]) * 0.55), None)
            if duplicate is None:
                found.append(candidate)
            else:
                duplicate["box"] = _merge_box(duplicate["box"], box)
    return sorted(found, key=lambda item: (item["box"][1], item["box"][0]))


def observe_chat_frame_visual(
    image: np.ndarray, frame_index: int, timestamp: float,
    *, bubbles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a chat-frame observation using visual features only (no OCR)."""
    height, width = image.shape[:2]
    bubbles = _detect_bubbles(image) if bubbles is None else bubbles
    left_count = sum(item["side"] == "left" for item in bubbles)
    right_count = sum(item["side"] == "right" for item in bubbles)
    center_count = sum(item["side"] == "center" for item in bubbles)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    target_width = 540
    target_height = max(1, round(height * target_width / max(width, 1)))
    edges = cv2.resize(edges, (target_width, target_height), interpolation=cv2.INTER_AREA)
    row_density = edges.mean(axis=1) / 255.0
    active_row_ratio = float(np.mean(row_density > 0.025))
    content_start, content_end = int(target_height * 0.10), int(target_height * 0.88)
    active_content_rows = row_density[content_start:content_end] > 0.025
    active_row_starts = int(np.sum(active_content_rows & ~np.r_[False, active_content_rows[:-1]]))
    has_text_block_candidate = active_row_starts >= 3 and 0.08 <= active_row_ratio <= 0.75

    bilateral = left_count > 0 and right_count > 0
    has_green = any(item["color"] == "green" for item in bubbles)
    repeated_card_rows = _has_repeated_card_rows(bubbles)
    score = 0.25 if len(bubbles) >= 2 else 0.0
    if len(bubbles) >= 4:
        score += 0.10
    if has_text_block_candidate and not bubbles:
        score += 0.25
    if bilateral:
        score += 0.25
    if has_green:
        score += 0.15
    aspect_ratio = height / max(width, 1)
    if 1.2 <= aspect_ratio <= 4.5 and 0.10 <= active_row_ratio <= 0.75:
        score += 0.15
    if repeated_card_rows:
        score -= 0.55
    score = round(max(0.0, min(1.0, score)), 4)
    is_chat = score >= 0.35 and bool(bubbles) and not repeated_card_rows
    features = {
        "is_chat_frame": is_chat,
        "chat_score": score,
        "aspect_ratio": round(aspect_ratio, 3),
        "active_row_ratio": round(active_row_ratio, 3),
        "bubble_count": len(bubbles),
        "left_bubble_count": left_count,
        "right_bubble_count": right_count,
        "center_bubble_count": center_count,
        "has_green_bubble": has_green,
        "has_repeated_card_rows": repeated_card_rows,
        "has_text_block_candidate": has_text_block_candidate,
    }
    return {
        "frame_index": frame_index, "timestamp": timestamp,
        "frame_id": frame_index, "video_time": timestamp,
        "frame_size": {"width": int(width), "height": int(height)},
        "is_chat_frame": is_chat, "chat_score": score,
        "visual_features": features, "bubbles": bubbles,
        "texts": [], "messages": [], "date_separators": [],
    }


def _ocr_lines(image: np.ndarray) -> list[dict[str, Any]]:
    raw = _ocr_engine().ocr(image, cls=True)
    lines = []
    for page in raw or []:
        for item in page or []:
            if not item or len(item) < 2 or not item[1]:
                continue
            text = str(item[1][0]).strip()
            if not text:
                continue
            points = item[0]
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            lines.append({"text": text, "confidence": float(item[1][1]),
                          "bbox": [int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))]})
    return sorted(lines, key=lambda item: (item["bbox"][1], item["bbox"][0]))


def _system_notice(text: str) -> bool:
    normalized = re.sub(r"\s+", "", text)
    return bool(re.search(r"撤回了一条消息|加入群聊|退出群聊|已添加|以上是打招呼的内容", normalized))


def _text_side(box: list[int], image_width: int) -> str:
    """Assign a side from geometry alone, for frames without detectable bubbles."""
    center = box[0] + box[2] / 2
    if center < image_width * 0.45:
        return "left"
    if center > image_width * 0.55:
        return "right"
    return "center"


def _group_text_lines(lines: list[dict[str, Any]], image_width: int,
                      image_height: int) -> list[list[dict[str, Any]]]:
    """Group unassigned OCR lines into paragraph-like message blocks.

    Lines are merged only when they share a side, keep the same left edge and
    sit within normal line spacing. Full-width lines, centered text and the
    top/bottom UI bands are dropped because they are rarely chat content.
    """
    blocks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for line in sorted(lines, key=lambda item: (item["bbox"][1], item["bbox"][0])):
        x, y, width, height = line["bbox"]
        if y < image_height * 0.10 or y + height > image_height * 0.88:
            continue
        if width < 24 or height < 10 or width > image_width * 0.80:
            continue
        side = _text_side(line["bbox"], image_width)
        if side == "center":
            continue
        if current:
            previous = current[-1]["line"]["bbox"]
            gap = y - (previous[1] + previous[3])
            if (side == current[-1]["side"] and abs(previous[0] - x) <= 30
                    and -4 <= gap <= max(6.0, 0.5 * min(previous[3], height))):
                current.append({"line": line, "side": side})
                continue
        if current:
            blocks.append(current)
        current = [{"line": line, "side": side}]
    if current:
        blocks.append(current)
    return blocks


def _block_box(block: list[dict[str, Any]]) -> list[int]:
    boxes = [entry["line"]["bbox"] for entry in block]
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[0] + box[2] for box in boxes)
    y2 = max(box[1] + box[3] for box in boxes)
    return [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]


def _block_message(block: list[dict[str, Any]], box: list[int], self_side: str,
                   frame_index: int, timestamp: float) -> dict[str, Any]:
    """Build a message-shaped record from a fallback text block."""
    lines = [entry["line"] for entry in block]
    side = block[0]["side"]
    speaker_role = "self" if side == self_side else "other"
    return {
        "text": "\n".join(line["text"] for line in lines).strip(),
        "confidence": round(mean(line["confidence"] for line in lines), 4),
        "bbox": box,
        "side": side,
        "speaker_role": speaker_role,
        "receiver_role": "conversation",
        "message_time": None,
        "time_status": "UNKNOWN",
        "time_source": None,
        "date_context": None,
        "frame_index": frame_index,
        "timestamp": timestamp,
        "frame_id": frame_index,
        "video_time": timestamp,
        "screen_y": box[1],
        "line_boxes": [line["bbox"] for line in lines],
        "source": "text_fallback",
    }


def recognize_chat_frame(image: np.ndarray, frame_index: int, timestamp: float) -> dict[str, Any]:
    """Recognize chat messages in one BGR frame using only this project's code.

    Bubbles remain the primary structural signal. Frames without any bubble
    (dark themes, custom skins, image bubbles) still run OCR and fall back to
    tightly stacked text lines, but only when both the left and right sides are
    present; that keeps ordinary document screenshots out of the chat gate.
    """
    bubbles = _detect_bubbles(image)
    height, width = image.shape[:2]
    lines = _ocr_lines(image)
    grouped: list[dict[str, Any]] = []
    green_bubbles = [bubble for bubble in bubbles if bubble["color"] == "green"]
    self_side = "right"
    if green_bubbles:
        right_count = sum(bubble["side"] == "right" for bubble in green_bubbles)
        left_count = sum(bubble["side"] == "left" for bubble in green_bubbles)
        self_side = "right" if right_count >= left_count else "left"
    assigned_lines: set[int] = set()
    for bubble in bubbles:
        box = bubble["box"]
        matched = [(index, line) for index, line in enumerate(lines) if _overlap(box, line["bbox"]) >=
                   line["bbox"][2] * line["bbox"][3] * 0.45]
        if not matched:
            continue
        for index, _ in matched:
            assigned_lines.add(index)
        matched_lines = [line for _, line in matched]
        text = "\n".join(line["text"] for line in matched_lines).strip()
        if not text:
            continue
        side = bubble["side"]
        speaker_role = "system" if side == "center" else "self" if side == self_side else "other"
        grouped.append({
            "text": text,
            "confidence": round(mean(line["confidence"] for line in matched_lines), 4),
            "bbox": box,
            "side": side,
            "speaker_role": speaker_role,
            "receiver_role": "conversation" if speaker_role != "system" else None,
            "message_time": None,
            "time_status": "UNKNOWN",
            "time_source": None,
            "date_context": None,
            "frame_index": frame_index,
            "timestamp": timestamp,
            "frame_id": frame_index,
            "video_time": timestamp,
            "screen_y": box[1],
            "line_boxes": [line["bbox"] for line in matched_lines],
        })
    date_separators = []
    fallback_lines = []
    for index, line in enumerate(lines):
        if index in assigned_lines:
            continue
        time_value = is_date_separator(line["text"], line["bbox"], height, width)
        if time_value:
            date_separators.append({"text": line["text"], "bbox": line["bbox"],
                                    "time_value": time_value, "confidence": line["confidence"]})
        elif _system_notice(line["text"]):
            grouped.append({"text": line["text"], "confidence": line["confidence"],
                            "bbox": line["bbox"], "side": "center", "speaker_role": "system",
                            "receiver_role": None, "message_time": None,
                            "time_status": "UNKNOWN", "time_source": None, "date_context": None,
                            "frame_index": frame_index, "timestamp": timestamp,
                            "frame_id": frame_index, "video_time": timestamp,
                            "screen_y": line["bbox"][1],
                            "line_boxes": [line["bbox"]]})
        else:
            fallback_lines.append(line)

    # Bubble detection can miss an entire theme (dark mode, custom skins).
    # Group the remaining content-area lines so those frames are not silently
    # empty. A two-sided layout is required so stray one-sided UI labels and
    # document screenshots cannot open the chat gate.
    fallback_blocks = _group_text_lines(fallback_lines, width, height)
    sides = {block[0]["side"] for block in fallback_blocks}
    if {"left", "right"} <= sides:
        bubble_boxes = [bubble["box"] for bubble in bubbles]
        for block in fallback_blocks:
            box = _block_box(block)
            if any(_overlap(box, bubble) >= 0.5 * max(1, box[2] * box[3])
                   for bubble in bubble_boxes):
                continue
            grouped.append(_block_message(block, box, self_side, frame_index, timestamp))
    chat_messages = [message for message in grouped if message.get("speaker_role") != "system"]
    date_separators.sort(key=lambda item: item["bbox"][1])
    chat_messages.sort(key=lambda item: item["bbox"][1])
    for separator in date_separators:
        following = [message for message in chat_messages
                     if message["bbox"][1] > separator["bbox"][1]]
        if following and separator["time_value"].get("minute_of_day") is not None:
            # A clock divider belongs to the next message only; it is not copied
            # as the send time of every later bubble in the frame.
            target = min(following, key=lambda item: item["bbox"][1])
            target["message_time"] = separator["time_value"]["raw"]
            target["time_status"] = "RECOGNIZED"
            target["time_source"] = "date_separator"
            target["date_context"] = separator["time_value"].get("date_context")
    for message in chat_messages:
        if message.get("date_context"):
            continue
        preceding_dates = [item for item in date_separators
                           if item["bbox"][1] <= message["bbox"][1]
                           and item["time_value"].get("date_context")]
        if preceding_dates:
            message["date_context"] = max(preceding_dates, key=lambda item: item["bbox"][1])["time_value"]["date_context"]
    grouped.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    visual = observe_chat_frame_visual(image, frame_index, timestamp, bubbles=bubbles)
    return {"frame_index": frame_index, "timestamp": timestamp,
            "frame_id": frame_index, "video_time": timestamp,
            "frame_size": {"width": int(width), "height": int(height)},
            "is_chat_frame": visual["is_chat_frame"],
            "chat_score": visual["chat_score"],
            "visual_features": visual["visual_features"],
            "bubbles": bubbles,
            "texts": lines, "messages": grouped, "date_separators": date_separators}


def evaluate_chat_frame(image: np.ndarray, frame_index: int, timestamp: float,
                        *, run_ocr_if_needed: bool = True) -> dict[str, Any]:
    """Combine layout evidence with OCR evidence for a single frame verdict."""
    visual = observe_chat_frame_visual(image, frame_index, timestamp)
    features = visual["visual_features"]
    bubbles = visual["bubbles"]
    score = float(visual["chat_score"])
    reasons: list[str] = []

    left_count = int(features.get("left_bubble_count", 0))
    right_count = int(features.get("right_bubble_count", 0))
    bubble_count = int(features.get("bubble_count", 0))
    has_green = bool(features.get("has_green_bubble"))

    if left_count > 0 and right_count > 0 and bubble_count < 3 and not has_green:
        score -= 0.25
        reasons.append("weak_bilateral_without_green")
    if features.get("has_repeated_card_rows"):
        reasons.append("repeated_card_grid_layout")
        score -= 0.20

    if (bubble_count == 0 and score < 0.35
            and not features.get("has_text_block_candidate")):
        reasons.append("no_bubbles_low_visual_score")
        verdict = "NON_CHAT"
        score = max(0.0, min(1.0, score))
        visual["chat_score"] = round(score, 4)
        features["chat_score"] = visual["chat_score"]
        visual["is_chat_frame"] = False
        return {"verdict": verdict, "is_chat": False, "score": visual["chat_score"],
                "reasons": reasons, "observation": visual}

    if features.get("has_repeated_card_rows") and not has_green:
        reasons.append("strong_card_grid_rejection")
        verdict = "NON_CHAT"
        score = max(0.0, min(1.0, score))
        visual["chat_score"] = round(score, 4)
        features["chat_score"] = visual["chat_score"]
        visual["is_chat_frame"] = False
        return {"verdict": verdict, "is_chat": False, "score": visual["chat_score"],
                "reasons": reasons, "observation": visual}

    score = max(0.0, min(1.0, score))
    if not run_ocr_if_needed:
        is_chat = score >= 0.55 and bubble_count >= 2
        verdict = "CHAT" if is_chat else "UNCERTAIN"
        reasons.append("visual_only_assessment")
        visual["chat_score"] = round(score, 4)
        features["chat_score"] = visual["chat_score"]
        visual["is_chat_frame"] = is_chat
        return {"verdict": verdict, "is_chat": is_chat, "score": visual["chat_score"],
                "reasons": reasons, "observation": visual}

    recognized = recognize_chat_frame(image, frame_index, timestamp)
    messages = recognized.get("messages", [])
    chat_messages = [message for message in messages
                     if message.get("speaker_role") != "system"]
    system_messages = [message for message in messages
                       if message.get("speaker_role") == "system"]
    valid_messages = [message for message in chat_messages
                      if re.search(r"[A-Za-z0-9\u3400-\u9fff]",
                                   str(message.get("text") or ""))]
    date_separators = recognized.get("date_separators", [])

    if len(valid_messages) >= 2:
        score += 0.25
        reasons.append("multiple_chat_messages")
    elif len(valid_messages) == 1 and (system_messages or date_separators or bubble_count >= 2):
        score += 0.15
        reasons.append("single_message_with_context")
    elif not valid_messages and not system_messages:
        score -= 0.45
        reasons.append("no_valid_chat_messages_after_ocr")

    score = round(max(0.0, min(1.0, score)), 4)
    is_chat = score >= 0.60 and bool(valid_messages or system_messages)
    verdict = "CHAT" if is_chat else "NON_CHAT" if score <= 0.35 else "UNCERTAIN"
    recognized["chat_score"] = score
    recognized["visual_features"]["chat_score"] = score
    recognized["is_chat_frame"] = is_chat
    return {"verdict": verdict, "is_chat": is_chat, "score": score,
            "reasons": reasons, "observation": recognized}
