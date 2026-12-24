from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
import cv2
import numpy as np
from loguru import logger

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.chatbox import find_message_boxes_in_image
from utils.chat_frame import read_image
from utils.paddleocr_main import run_ocr_raw
from utils.wechat_message_rules import (
    is_wechat_fixed_message,
    normalize_wechat_fixed_message,
)

FALLBACK_TIME_LABEL = "未找到上下文时间"

# 1. 英文月日年 + 时间: Nov9,202520:39 / Nov 10, 2025 19:46
ENG_DATE_TIME_RE = re.compile(
    r"^([A-Za-z]{3,9})\s*(\d{1,2})\s*,\s*(\d{4})\s*(\d{1,2}:\d{2}(?::\d{2})?)$"
)
# 2. 中文年月日 + 时间: 2025年11月10日19:46 / 11月10日 19:46
CN_DATE_TIME_RE = re.compile(
    r"^(?:(\d{2,4})年)?(\d{1,2})月(\d{1,2})日\s*(\d{1,2}:\d{2}(?::\d{2})?)$"
)
# 3. 相对日期 + 时间: Today10:17 / Yesterday 19:46 / 今天10:17 / 昨天 19:46
REL_DATE_TIME_RE = re.compile(
    r"^(today|yesterday|今天|昨天)\s*(\d{1,2}:\d{2}(?::\d{2})?)$",
    re.IGNORECASE,
)
# 4. 斜杠/横线日期 + 时间: 10/9 10:17 / 10/909:39 / 10/909:89 / 2025-11-10 19:46
SLASH_DATE_TIME_RE = re.compile(
    r"^(\d{1,4})[/-](\d{1,2}?)\s*(\d{1,2}:\d{1,2}(?::\d{1,2})?)$"
)
SLASH_FULL_DATE_TIME_RE = re.compile(
    r"^(\d{1,4})[/-](\d{1,2})[/-](\d{1,4})\s*(\d{1,2}:\d{1,2}(?::\d{1,2})?)$"
)
# 5. 居中时间分隔线宽松匹配（如浅灰色居中时间 `10/9 09:39`、`10/909:89` 等 OCR 轻微错位数字）
CENTER_TIME_SEP_RE = re.compile(
    r"^(?:\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,4})?\s*)?\d{1,2}[:：.]\d{1,2}(?:[:：.]\d{1,2})?$"
)
TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
TIME_PARTS_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
FRAME_FILENAME_RE = re.compile(r"^frame_(\d+)_(\d+(?:\.\d+)?)s$")

AMOUNT_RE = re.compile(r"^([¥￥$€])\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)$")
TRANSFER_KEYWORDS = (
    # English card type and status labels.
    "transfer", "payment", "accepted", "declined", "expired", "refunded",
    "pending", "completed", "received", "returned",
    # Chinese card type and status labels (including common WeChat wording).
    "转账", "付款", "收款", "已收款", "待收款", "已接受", "已确认",
    "待确认", "处理中", "已完成", "收款成功", "已拒绝", "已过期",
    "已退还", "已退回", "已退款", "已撤销",
)
CURRENCY_MAP = {"¥": "CNY", "￥": "CNY", "$": "USD", "€": "EUR"}
VIDEO_DURATION_RE = re.compile(r"^(\d{1,2}:\d{2}|\d{1,2}\s*[\"＂])$")
SHORT_LATIN_LABEL_RE = re.compile(r"^[A-Za-z]{1,6}$")
MESSAGE_POSITION_PADDING_Y = 5

# 常见微信表情/Emoji 兜底映射（当纯 Emoji 未被 OCR 检出时补充）
EMOJI_FALLBACK_MAP: Dict[str, str] = {
    "🙏": "[合十]",
    "👍": "[赞]",
    "👌": "[OK]",
    "🤝": "[握手]",
    "😄": "[笑]",
    "😂": "[笑哭]",
    "🤣": "[破涕为笑]",
    "😊": "[微笑]",
    "😉": "[眨眼]",
    "🥲": "[含泪微笑]",
    "😅": "[汗]",
    "🤔": "[思考]",
    "😮": "[惊讶]",
    "😢": "[流泪]",
    "😭": "[大哭]",
    "❤️": "[爱心]",
    "❤": "[爱心]",
    "🎉": "[庆祝]",
    "🔥": "[火]",
    "❄️": "[雪花]",
    "❄": "[雪花]",
    "⛷️": "[滑雪]",
    "⛷": "[滑雪]",
}


def parse_frame_filename(file_name: str) -> Tuple[Optional[int], Optional[float]]:
    """Extract the zero-based frame index and video time from a frame filename."""
    match = FRAME_FILENAME_RE.fullmatch(Path(file_name).stem)
    if match is None:
        return None, None
    return int(match.group(1)), float(match.group(2))


def box_center(box: List[List[float]]) -> Tuple[float, float]:
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def item_bounds(item: Dict[str, Any]) -> List[float]:
    """Return an item's axis-aligned bounds as [left, top, right, bottom]."""
    if item.get("bbox"):
        return item["bbox"]

    box = item.get("box", [])
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return [min(xs), min(ys), max(xs), max(ys)]


def item_position(item: Dict[str, Any]) -> List[int]:
    """Return rounded [x, y, width, height] coordinates for an item."""
    left, top, right, bottom = item_bounds(item)
    x, y = round(left), round(top)
    return [x, y, max(0, round(right) - x), max(0, round(bottom) - y)]


def _overlaps_message_bubble(
    item: Dict[str, Any],
    bubble_detections: List[Dict[str, Any]],
    min_item_overlap: float = 0.20,
) -> bool:
    """Return whether a meaningful part of an OCR box overlaps a detected bubble."""
    left, top, right, bottom = item_bounds(item)
    item_area = max(1.0, (right - left) * (bottom - top))
    for detection in bubble_detections:
        bubble_left, bubble_top, bubble_right, bubble_bottom = detection["message_box"]
        overlap_width = max(0.0, min(right, bubble_right) - max(left, bubble_left))
        overlap_height = max(0.0, min(bottom, bubble_bottom) - max(top, bubble_top))
        if overlap_width * overlap_height / item_area >= min_item_overlap:
            return True
    return False


def _sender_from_bubble(
    detection: Dict[str, Any],
    width: int,
    receiver: Optional[str],
) -> str:
    """Use the detected WeChat bubble style, then edge alignment, for speaker identity."""
    color = detection.get("color")
    if color == "green":
        return "我"
    if color == "white":
        return receiver or "未识别"

    bubble_left, _, bubble_right, _ = detection["message_box"]
    left_gap = max(0.0, float(bubble_left))
    right_gap = max(0.0, float(width - bubble_right))
    if abs(left_gap - right_gap) <= max(8.0, width * 0.02):
        return "我" if (bubble_left + bubble_right) / 2 >= width / 2 else (receiver or "未识别")
    return (receiver or "未识别") if left_gap < right_gap else "我"


def _join_message_lines(lines: List[str]) -> str:
    """Join OCR text fragments from one message without inserting line breaks."""
    return "".join(line.strip() for line in lines if line.strip())


def merge_multiline_messages(
    messages: List[Dict[str, Any]],
    max_line_gap: int = 16,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """Merge consecutive OCR rows that belong to the same message bubble."""
    if not messages:
        return []

    merged: List[Dict[str, Any]] = []
    current = dict(messages[0])
    current["content"] = _join_message_lines([current["content"]])

    for message in messages[1:]:
        next_message = dict(message)
        next_message["content"] = _join_message_lines([next_message["content"]])

        cur_x, cur_y, cur_width, cur_height = current["position"]
        next_x, next_y, next_width, next_height = next_message["position"]
        cur_bottom = cur_y + cur_height
        next_bottom = next_y + next_height
        same_metadata = (
            current["sender"] == next_message["sender"]
            and current["timestamp"] == next_message["timestamp"]
            and current.get("msg_type", "text")
            == next_message.get("msg_type", "text")
        )
        same_bubble_position = current["position"] == next_message["position"]
        line_gap = next_y - cur_bottom
        adjacent_lines = -max_line_gap <= line_gap <= max_line_gap
        current_bubble_id = current.get("_bubble_id")
        next_bubble_id = next_message.get("_bubble_id")
        both_bubbles_detected = (
            current_bubble_id is not None and next_bubble_id is not None
        )
        same_detected_bubble = (
            both_bubbles_detected and current_bubble_id == next_bubble_id
        )
        no_bubble_detection = (
            current_bubble_id is None and next_bubble_id is None
        )

        should_merge = same_metadata and (
            same_detected_bubble
            or (no_bubble_detection and (same_bubble_position or adjacent_lines))
        )
        if debug:
            logger.debug(
                "[OCR MERGE] prev={!r} next={!r} prev_bubble={!r} next_bubble={!r} "
                "same_sender={} same_timestamp={} same_type={} same_position={} "
                "line_gap={} decision={}",
                current["content"], next_message["content"],
                current_bubble_id, next_bubble_id,
                current["sender"] == next_message["sender"],
                current["timestamp"] == next_message["timestamp"],
                current.get("msg_type", "text") == next_message.get("msg_type", "text"),
                same_bubble_position, line_gap,
                "merge" if should_merge else "keep-separate",
            )
        if should_merge:
            current["content"] += next_message["content"]
            left = min(cur_x, next_x)
            top = min(cur_y, next_y)
            right = max(cur_x + cur_width, next_x + next_width)
            bottom = max(cur_bottom, next_bottom)
            current["position"] = [left, top, right - left, bottom - top]
            continue

        merged.append(current)
        current = next_message

    merged.append(current)
    return merged


def _sanitize_time_str(raw_time: str) -> Optional[str]:
    """
    清洗 OCR 识别出的时间部分（如 `09:39`、`09:89`、`3:89` 等）：
    - 若分钟/秒超过 59（如 OCR 把 `39` 误识别成 `89`），按相邻数字纠偏或安全裁剪到 00~59；
    - 小时超过 23 时按模 24 兜底。
    """
    normalized = raw_time.strip().replace("：", ":").replace(".", ":")
    parts = normalized.split(":")
    if len(parts) < 2 or len(parts) > 3:
        return None
    try:
        h = int(parts[0])
        m = int(parts[1])
        s = int(parts[2]) if len(parts) == 3 else 0
    except ValueError:
        return None

    if h > 23:
        h = h % 24
    if m > 59:
        # 常见 OCR 错位如 89 -> 39 或 59
        m = 39 if m == 89 else min(59, m % 60)
    if s > 59:
        s = min(59, s % 60)

    if len(parts) == 3:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{h:02d}:{m:02d}"


def format_timestamp(target_date: date, time_text: str) -> Optional[str]:
    """Format a valid date and time as YYYY-MM-DD HH:mm:ss."""
    sanitized_time = _sanitize_time_str(time_text)
    if not sanitized_time:
        return None
    match = TIME_PARTS_RE.match(sanitized_time)
    if not match:
        return None

    hour, minute, second = match.groups()
    try:
        timestamp = datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            int(hour),
            int(minute),
            int(second or 0),
        )
    except ValueError:
        return None
    return timestamp.strftime("%Y-%m-%d %H:%M:%S")


def _safe_year_date(year: int, month: int, day: int) -> date:
    """构造指定年份的日期；若遇闰日 02-29 在平年不存在则回退到 02-28。"""
    try:
        return date(year, month, day)
    except ValueError:
        if month == 2 and day == 29:
            return date(year, 2, 28)
        raise


def _infer_short_date_year(
    month: int,
    day: int,
    anchor_date: Optional[date],
    fallback_date: date,
) -> int:
    """按聊天从早到晚的顺序推断短日期。参考日期是上限，不是上一条消息。"""
    if anchor_date is None:
        return fallback_date.year - int((month, day) > (fallback_date.month, fallback_date.day))
    year = anchor_date.year + int((month, day) < (anchor_date.month, anchor_date.day))
    if (year, month, day) > (fallback_date.year, fallback_date.month, fallback_date.day):
        return anchor_date.year
    return year


def parse_timestamp_text(
    text: str,
    reference_date: Optional[date] = None,
    context_date: Optional[date] = None,
) -> Optional[str]:
    """
    识别常见聊天时间戳并返回标准化字符串；无法识别则返回 None。
    支持通过 context_date 结合上下游时间线自动增减年份，并兼容 OCR 轻微错位的时间（如 `10/909:89`）。
    """
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return None

    ref_date = reference_date or date.today()
    anchor_date = context_date or reference_date

    # 1) 英文月日年 + 时间
    m = ENG_DATE_TIME_RE.match(cleaned)
    if m:
        month_str, day_str, year_str, time_str = m.groups()
        try:
            target_day = datetime.strptime(
                f"{month_str[:3]} {int(day_str)} {year_str}", "%b %d %Y"
            ).date()
        except ValueError:
            return None
        return format_timestamp(target_day, time_str)

    # 2) 中文年月日 + 时间
    m = CN_DATE_TIME_RE.match(cleaned)
    if m:
        year_str, month_str, day_str, time_str = m.groups()
        month_i, day_i = int(month_str), int(day_str)
        if year_str:
            year_i = int(year_str)
            if year_i < 100:
                year_i += 2000
        else:
            year_i = _infer_short_date_year(month_i, day_i, context_date, ref_date)
        try:
            target_day = _safe_year_date(year_i, month_i, day_i)
        except ValueError:
            return None
        return format_timestamp(target_day, time_str)

    # 3) 相对日期（Today / Yesterday / 今天 / 昨天）
    m = REL_DATE_TIME_RE.match(cleaned)
    if m:
        rel_word, time_str = m.groups()
        base_day = anchor_date or ref_date
        rel_lower = rel_word.lower()
        if rel_lower in ("yesterday", "昨天"):
            target_day = base_day - timedelta(days=1)
        else:
            target_day = base_day
        return format_timestamp(target_day, time_str)

    # 4a) 完整年月日斜杠/横线日期 + 时间
    m = SLASH_FULL_DATE_TIME_RE.match(cleaned)
    if m:
        first, second, third, time_str = m.groups()
        if len(first) == 4:
            year_i, month_i, day_i = int(first), int(second), int(third)
        else:
            month_i, day_i, year_i = int(first), int(second), int(third)
            if year_i < 100:
                year_i += 2000
        try:
            target_day = _safe_year_date(year_i, month_i, day_i)
        except ValueError:
            return None
        return format_timestamp(target_day, time_str)

    # 4b) 月/日 + 时间（兼容粘连或 OCR 错位如 `10/9 09:39`、`10/909:39`、`10/909:89`）
    m = SLASH_DATE_TIME_RE.match(cleaned)
    if m:
        month_s, day_s, time_str = m.groups()
        month_i, day_i = int(month_s), int(day_s)
        year_i = _infer_short_date_year(month_i, day_i, context_date, ref_date)
        try:
            target_day = _safe_year_date(year_i, month_i, day_i)
        except ValueError:
            return None
        return format_timestamp(target_day, time_str)

    # 5) 纯时分秒，使用上下文日期或参考日期。
    if TIME_ONLY_RE.match(cleaned):
        return format_timestamp(anchor_date or ref_date, cleaned)

    return None


def _is_centered_time_separator_candidate(
    item: Dict[str, Any],
    width: int,
    bubble_detections: List[Dict[str, Any]],
    reference_date: Optional[date] = None,
) -> bool:
    """
    判断某条 OCR 文本是否为居中时间分隔线：
    - 常规 parse_timestamp_text 可直接解析；或
    - 处于消息流居中区域且不在气泡内，文本匹配时间/日期+时间格式（如 `10/909:89`、`10/909:39`）。
    """
    centered = abs(item["cx"] - width / 2) <= width * 0.22
    overlaps_bubble = _overlaps_message_bubble(item, bubble_detections)
    if not centered or overlaps_bubble:
        return False

    if parse_timestamp_text(item["text"], reference_date=reference_date) is not None:
        return True

    cleaned = re.sub(r"\s+", " ", item["text"].strip())
    return bool(CENTER_TIME_SEP_RE.match(cleaned))

def _reconcile_year_shifts(
    messages: List[Dict[str, Any]],
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    当聊天记录中出现“先出现短日期（无年份），随后出现明确带年份的完整日期”时，
    仅在短日期所在上下文确实处于跨年边界时才同步年份；
    若后续显式日期与短日期本身就在同一年（如 9-28 与 2026-10-09），则保留短日期各自推断出的年份（2026）。
    """
    if not messages:
        return messages

    dated_indices: List[Tuple[int, date]] = []
    for idx, msg in enumerate(messages):
        ts_str = msg.get("timestamp")
        if not ts_str or ts_str == FALLBACK_TIME_LABEL:
            continue
        if msg.get("_has_explicit_year"):
            try:
                dated_indices.append((idx, datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").date()))
            except ValueError:
                pass

    if not dated_indices:
        return messages

    first_explicit_idx, first_explicit_date = dated_indices[0]
    for idx in range(0, first_explicit_idx):
        msg = messages[idx]
        if msg.get("_has_explicit_year") or msg.get("timestamp") == FALLBACK_TIME_LABEL:
            continue
        try:
            cur_dt = datetime.strptime(msg["timestamp"], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        # 仅当显式日期为更早年份，且当前日期月份明显晚于显式日期（例如 12 月短日期后接次年 1 月显式日期）
        # 才回退年份；同一年内的正常前后日期不强行改写。
        if (
            cur_dt.year > first_explicit_date.year
            and (cur_dt.month - first_explicit_date.month) > 6
        ):
            shifted_day = _safe_year_date(first_explicit_date.year, cur_dt.month, cur_dt.day)
            new_ts = cur_dt.replace(
                year=shifted_day.year, month=shifted_day.month, day=shifted_day.day
            ).strftime("%Y-%m-%d %H:%M:%S")
            if debug:
                logger.debug("[YEAR SHIFT] idx={} {} -> {}", idx,
                             msg["timestamp"], new_ts)
            msg["timestamp"] = new_ts

    return messages


def merge_transfer_cards(
    body_items: List[Dict[str, Any]],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """合并金额及其附近的转账状态/类型 OCR 行。"""
    merged: List[Dict[str, Any]] = []
    used = set()
    max_dy = 0.22 * width
    max_dx = 0.22 * width

    for i, item in enumerate(body_items):
        if i in used:
            continue

        amount_match = AMOUNT_RE.match(re.sub(r"\s+", "", item["text"]))
        if not amount_match:
            merged.append(item)
            used.add(i)
            continue

        cluster_indices = [i]
        for j, candidate in enumerate(body_items):
            if j == i or j in used:
                continue
            same_side = (candidate["cx"] > width * 0.5) == (item["cx"] > width * 0.5)
            nearby = (
                abs(candidate["cy"] - item["cy"]) <= max_dy
                and abs(candidate["cx"] - item["cx"]) <= max_dx
            )
            candidate_text = re.sub(r"\s+", "", candidate["text"]).lower()
            has_transfer_keyword = any(
                keyword in candidate_text for keyword in TRANSFER_KEYWORDS
            )
            if same_side and nearby and has_transfer_keyword:
                cluster_indices.append(j)

        cluster = [body_items[index] for index in cluster_indices]
        amount_match = AMOUNT_RE.match(re.sub(r"\s+", "", item["text"]))
        symbol, amount_text = amount_match.groups()
        amount = float(amount_text.replace(",", ""))
        status_parts = [
            part["text"] for index, part in zip(cluster_indices, cluster)
            if index != i
        ]
        bounds = [item_bounds(part) for part in cluster]
        merged.append({
            "text": f"[转账 {CURRENCY_MAP[symbol]} {amount:.2f} ({' / '.join(status_parts) or '状态未知'})]",
            "cx": sum(part["cx"] for part in cluster) / len(cluster),
            "cy": sum(part["cy"] for part in cluster) / len(cluster),
            "msg_type": "transfer",
            "bbox": [
                min(bound[0] for bound in bounds),
                min(bound[1] for bound in bounds),
                max(bound[2] for bound in bounds),
                max(bound[3] for bound in bounds),
            ],
        })
        used.update(cluster_indices)

    return _sort_reading_order(merged)


def detect_media_bubbles(
    img: Any,
    items: List[Dict[str, Any]],
    header_bottom_y: float,
    chat_bottom_y: float,
) -> List[Dict[str, Any]]:
    """Detect likely rectangular image/video thumbnails and retain their bounds."""
    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    )
    contours, _ = cv2.findContours(
        closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    media_items: List[Dict[str, Any]] = []
    min_w, max_w = 0.15 * width, 0.55 * width
    min_h, max_h = 0.16 * width, 0.95 * width
    for contour in contours:
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if not (min_w <= box_w <= max_w and min_h <= box_h <= max_h):
            continue
        cy = y + box_h / 2.0
        if not (header_bottom_y < cy < chat_bottom_y):
            continue

        cx = x + box_w / 2.0
        contained = [
            item for item in items
            if x <= item["cx"] <= x + box_w and y <= item["cy"] <= y + box_h
        ]
        duration = next((
            match.group(1).strip()
            for item in contained
            if (match := VIDEO_DURATION_RE.match(item["text"].strip()))
        ), None)
        meaningful_text = [
            item["text"].strip() for item in contained
            if not VIDEO_DURATION_RE.match(item["text"].strip())
            and len(item["text"].strip()) >= 6
            and not item["text"].strip().replace(".", "", 1).isdigit()
        ]
        if meaningful_text:
            continue

        bbox = [x, y, x + box_w, y + box_h]
        duplicate = next((
            media for media in media_items
            if abs(media["cx"] - cx) < 0.08 * width
            and abs(media["cy"] - cy) < 0.12 * width
        ), None)
        if duplicate:
            old_area = (duplicate["bbox"][2] - duplicate["bbox"][0]) * (
                duplicate["bbox"][3] - duplicate["bbox"][1]
            )
            if box_w * box_h > old_area:
                media_items.remove(duplicate)
            else:
                continue

        msg_type = "video" if duration else "image"
        media_items.append({
            "box": [[x, y], [x + box_w, y], [x + box_w, y + box_h], [x, y + box_h]],
            "text": f"[视频 {duration}]" if duration else "[图片]",
            "score": 1.0,
            "cx": cx,
            "cy": cy,
            "msg_type": msg_type,
            "duration": duration,
            "bbox": bbox,
        })

    return media_items


def _fallback_empty_bubbles_with_emoji(
    img: Any,
    bubble_detections: List[Dict[str, Any]],
    body_items: List[Dict[str, Any]],
    header_bottom_y: float,
    chat_bottom_y: float,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    针对检测到了气泡框但内部没有任何 OCR 文本检出的气泡（常见于纯 Emoji/表情气泡），
    按模板匹配或 `[表情]` 占位补全。
    """
    if not bubble_detections:
        return body_items

    height, width = img.shape[:2]
    enriched = list(body_items)

    emoji_templates: List[Tuple[str, Any]] = []
    for font_candidate in (
        Path("C:/Windows/Fonts/seguiemj.ttf"),
        Path("C:/Windows/Fonts/NotoEmoji-Regular.ttf"),
    ):
        if font_candidate.exists():
            try:
                from PIL import Image, ImageDraw, ImageFont
                for sym, label in EMOJI_FALLBACK_MAP.items():
                    canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
                    draw = ImageDraw.Draw(canvas)
                    font = ImageFont.truetype(str(font_candidate), 44)
                    draw.text((8, 6), sym, font=font, embedded_color=True)
                    arr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGBA2GRAY)
                    if arr is not None and arr.max() > 0:
                        emoji_templates.append((label, arr))
                break
            except Exception:
                pass

    for b_idx, det in enumerate(bubble_detections):
        bx1, by1, bx2, by2 = det["box"]
        mb1, my1, mb2, my2 = det["message_box"]
        b_cx = (mb1 + mb2) / 2.0
        b_cy = (my1 + my2) / 2.0
        if not (header_bottom_y * 0.5 <= b_cy <= chat_bottom_y + 12):
            continue

        has_content = any(
            (
                (mb1 - 12 <= it["cx"] <= mb2 + 12 and my1 - 8 <= it["cy"] <= my2 + 8)
                or (
                    max(bx1, item_bounds(it)[0]) < min(bx2, item_bounds(it)[2])
                    and max(by1, item_bounds(it)[1]) < min(by2, item_bounds(it)[3])
                )
            )
            for it in enriched
        )
        if has_content:
            continue

        matched_label: Optional[str] = None
        if emoji_templates:
            crop = img[max(0, int(my1)):min(height, int(my2)), max(0, int(mb1)):min(width, int(mb2))]
            if crop.size > 0:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                best_score = 0.0
                for label, tmpl in emoji_templates:
                    th, tw = tmpl.shape[:2]
                    if crop_gray.shape[0] >= th and crop_gray.shape[1] >= tw:
                        res = cv2.matchTemplate(crop_gray, tmpl, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        if max_val > best_score:
                            best_score = float(max_val)
                            if best_score >= 0.48:
                                matched_label = label

        fallback_text = matched_label or "[表情]"
        if debug:
            logger.debug(
                "[EMOJI FALLBACK] bubble_id={} color={!r} center=({:.1f},{:.1f}) "
                "content={!r}",
                b_idx, det.get("color"), b_cx, b_cy, fallback_text,
            )
        enriched.append({
            "box": [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
            "text": fallback_text,
            "score": 0.5,
            "cx": b_cx,
            "cy": b_cy,
            "msg_type": "emoji",
        })

    return sorted(enriched, key=lambda it: it["cy"])


def assign_send_times(
    raw_items: List[Dict[str, Any]],
    width: int,
    reference_date: Optional[date] = None,
    receiver: Optional[str] = None,
    bubble_detections: Optional[List[Dict[str, Any]]] = None,
    image_height: Optional[int] = None,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    从上到下计算每条消息的发送时间：
    - 遇到时间文本，更新 current_time（并同步后续短日期的参考年份/日期）并跳过该行；
    - 若上方无任何时间锚点，则标记为 '未找到上下文时间'。
    """
    current_time: Optional[str] = None
    active_ref_date: Optional[date] = None
    has_explicit_year_context = False
    messages: List[Dict[str, Any]] = []

    for it in raw_items:
        text = it["text"]
        cx = it["cx"]

        if it.get("_is_time_separator"):
            parsed_time = parse_timestamp_text(
                text,
                reference_date=reference_date,
                context_date=active_ref_date,
            )
            if parsed_time is not None:
                current_time = parsed_time
                has_explicit_year_context = bool(
                    ENG_DATE_TIME_RE.match(re.sub(r"\s+", " ", text.strip()))
                    or re.match(r"^\d{2,4}年", text.strip())
                    or re.match(r"^\d{4}[/-]", text.strip())
                )
                try:
                    active_ref_date = datetime.strptime(
                        parsed_time, "%Y-%m-%d %H:%M:%S"
                    ).date()
                except ValueError:
                    pass
            continue

        # 过滤单字符非字母数字噪点
        if len(text) <= 1 and not text.isalnum():
            continue

        is_system_notice = is_wechat_fixed_message(text)
        msg_type = "system" if is_system_notice else it.get("msg_type", "text")
        position = item_position(it)
        matching_detection = None
        matching_detection_index = None
        sender_detection = None
        match_mode = "none"
        if is_system_notice:
            _, top, _, bottom = item_bounds(it)
            y1 = max(0, round(top) - MESSAGE_POSITION_PADDING_Y)
            y2 = round(bottom) + MESSAGE_POSITION_PADDING_Y
            if image_height is not None:
                y2 = min(image_height, y2)
            position = [0, y1, width, max(0, y2 - y1)]
        elif bubble_detections is not None:
            item_left, item_top, item_right, item_bottom = item_bounds(it)
            vertical_matches = [
                (index, detection)
                for index, detection in enumerate(bubble_detections)
                if max(item_top, detection["message_box"][1])
                < min(item_bottom, detection["message_box"][3])
            ]
            horizontal_matches = [
                (index, detection) for index, detection in vertical_matches
                if (detection["message_box"][0] <= cx < detection["message_box"][2]
                    or max(item_left, detection["message_box"][0])
                    < min(item_right, detection["message_box"][2]))
            ]
            matching_detections = horizontal_matches or vertical_matches
            if matching_detections:
                matching_detection_index, matching_detection = min(
                    matching_detections,
                    key=lambda candidate_pair: abs(
                        it["cy"]
                        - (candidate_pair[1]["message_box"][1]
                           + candidate_pair[1]["message_box"][3]) / 2
                    ),
                )
                match_mode = "horizontal" if horizontal_matches else "vertical-only"
                if horizontal_matches:
                    sender_detection = matching_detection
                x1, y1, x2, y2 = matching_detection["box"]
                position = [
                    round(x1),
                    round(y1),
                    max(0, round(x2) - round(x1)),
                    max(0, round(y2) - round(y1)),
                ]
            else:
                _, top, _, bottom = item_bounds(it)
                y1 = max(0, round(top) - MESSAGE_POSITION_PADDING_Y)
                y2 = round(bottom) + MESSAGE_POSITION_PADDING_Y
                if image_height is not None:
                    y2 = min(image_height, y2)
                position = [0, y1, width, max(0, y2 - y1)]

        if is_system_notice:
            sender = "系统"
        elif sender_detection is not None:
            sender = _sender_from_bubble(sender_detection, width, receiver)
        else:
            sender = "我" if cx > width * 0.5 else (receiver or "未识别")
        message = {
            "sender": sender,
            "timestamp": current_time if current_time is not None else FALLBACK_TIME_LABEL,
            "content": text,
            "position": position,
            "msg_type": msg_type,
            "_bubble_id": matching_detection_index,
            "_has_explicit_year": has_explicit_year_context,
        }
        if debug:
            detection = matching_detection or {}
            logger.debug(
                "[OCR ASSIGN] text={!r} center=({:.1f},{:.1f}) bubble_id={!r} "
                "match={} bubble_color={!r} bubble_box={!r} sender={!r} timestamp={!r}",
                text, cx, it["cy"], matching_detection_index, match_mode,
                detection.get("color"), detection.get("message_box"),
                sender, message["timestamp"],
            )
        messages.append(message)

    return _reconcile_year_shifts(messages, debug=debug)


def coalesce_adjacent_message_positions(
    messages: List[Dict[str, Any]],
    width: int,
) -> None:
    """Give same-row OCR fragments one shared full-width message position."""
    if not messages:
        return

    group_start = 0
    group_top = messages[0]["position"][1]
    group_bottom = group_top + messages[0]["position"][3]

    def apply_group(end: int) -> None:
        if end - group_start <= 1:
            return
        position = [0, group_top, width, max(0, group_bottom - group_top)]
        for grouped_message in messages[group_start:end]:
            grouped_message["position"] = position.copy()

    for index in range(1, len(messages)):
        message = messages[index]
        y, height = message["position"][1], message["position"][3]
        same_message_row = all(
            message[field] == messages[group_start][field]
            for field in ("sender", "timestamp", "msg_type")
        )
        same_bubble = (
            message.get("_bubble_id") == messages[group_start].get("_bubble_id")
        )
        if same_message_row and same_bubble and y <= group_bottom:
            group_top = min(group_top, y)
            group_bottom = max(group_bottom, y + height)
            continue

        apply_group(index)
        group_start = index
        group_top = y
        group_bottom = y + height

    apply_group(len(messages))


def is_left_avatar_label(
    item: Dict[str, Any],
    width: int,
    bubble_detections: List[Dict[str, Any]],
) -> bool:
    """Filter short OCR labels in the left avatar column outside message bubbles."""
    if item["cx"] >= 0.16 * width:
        return False
    if SHORT_LATIN_LABEL_RE.fullmatch(item["text"].strip()) is None:
        return False
    return not any(
        detection["message_box"][0] <= item["cx"] < detection["message_box"][2]
        and detection["message_box"][1] <= item["cy"] < detection["message_box"][3]
        for detection in bubble_detections
    )


def _item_height(item: Dict[str, Any]) -> float:
    _, top, _, bottom = item_bounds(item)
    return max(1.0, float(bottom - top))


def _sort_reading_order(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    按阅读顺序排序 OCR 条目：
    同一行内由于倾斜或基线微小起伏导致 cy 相差不到半行高时，优先按从左到右（cx）排序，
    避免同一行内的文字片段（如“双11，”与“我看看能做一个切换，少”）被 cy 抖动打乱顺序。
    """
    if len(items) <= 1:
        return list(items)

    remaining = sorted(items, key=lambda it: (it["cy"], it["cx"]))
    ordered: List[Dict[str, Any]] = []

    while remaining:
        anchor = remaining.pop(0)
        line_h = _item_height(anchor)
        line_tol = max(10.0, line_h * 0.65)
        same_line = [anchor]
        still_remaining: List[Dict[str, Any]] = []

        for cand in remaining:
            # 同一水平行且横向不发生明显换行重叠时归入同一视觉行
            if abs(cand["cy"] - anchor["cy"]) <= line_tol:
                same_line.append(cand)
            else:
                still_remaining.append(cand)

        same_line.sort(key=lambda it: it["cx"])
        ordered.extend(same_line)
        remaining = still_remaining

    return ordered


def ocr_long_pic(
    image_path: str | Path,
    *,
    recipient: str | None = None,
    platform: str = "GENERIC",
    reference_date: date | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    """一次识别整张长图，保留全图坐标和消息顺序。"""
    return parse_chat_content(
        read_image(image_path), file_name=Path(image_path).name,
        mode="long_pic", recipient=recipient, platform=platform,
        reference_date=reference_date, debug=debug,
    )


def parse_chat_content(
    img: np.ndarray,
    *,
    file_name: str,
    mode: Literal["frame", "long_pic"],
    recipient: str | None,
    platform: str,
    reference_date: date | None,
    debug: bool,
) -> dict[str, Any]:
    """对传入的完整正文数组执行一次 OCR，所有位置均相对此数组。"""
    height, width = img.shape[:2]
    recipient = (recipient or "").strip() or None
    frame_index, timestamp_seconds = parse_frame_filename(file_name)
    source = {
        "file_name": file_name,
        "platform": platform,
        "recipient": recipient,
        "width": width,
        "height": height,
        "frame_index": frame_index,
        "timestamp_seconds": timestamp_seconds,
        "ocr_mode": mode,
        "content_region": {
            "top_y": 0, "bottom_y": height,
            "top_margin_ratio": 0.0, "bottom_margin_ratio": 0.0,
        },
    }

    result = run_ocr_raw(img, cls=True)
    bubble_detections = find_message_boxes_in_image(
        img, chat_top_ratio=0.0, chat_bottom_ratio=1.0,
        padding_y=MESSAGE_POSITION_PADDING_Y,
    )
    items: List[Dict[str, Any]] = []
    for page in result or []:
        for box, (raw_text, score) in page or []:
            text = str(raw_text).strip()
            if not text:
                continue
            cx, cy = box_center(box)
            items.append({
                "box": box,
                "text": normalize_wechat_fixed_message(text),
                "score": float(score),
                "cx": cx,
                "cy": cy,
            })

    items = _sort_reading_order(items)
    if debug:
        logger.debug("[OCR] mode={} body={}x{} lines={}", mode, width, height, len(items))
    if not items:
        return {"source": source, "time_separators": [], "messages": []}

    time_separator_items = [
        item for item in items
        if _is_centered_time_separator_candidate(
            item=item, width=width, bubble_detections=bubble_detections,
            reference_date=reference_date,
        )
    ]
    for item in time_separator_items:
        item["_is_time_separator"] = True

    body_items = [
        it for it in items
        if "hold to convert" not in it["text"].lower()
        and it["text"].strip() not in {"按住说话", "Hold to talk"}
        and not is_left_avatar_label(it, width, bubble_detections)
    ]
    media_items = detect_media_bubbles(
        img, items, header_bottom_y=0, chat_bottom_y=height,
    )
    for media in media_items:
        x1, y1, x2, y2 = media["bbox"]
        body_items = [
            item for item in body_items
            if not (x1 <= item["cx"] <= x2 and y1 <= item["cy"] <= y2)
        ]
    body_items.extend(media_items)
    body_items = _fallback_empty_bubbles_with_emoji(
        img=img,
        bubble_detections=bubble_detections,
        body_items=body_items,
        header_bottom_y=0,
        chat_bottom_y=height,
    )
    body_items = _sort_reading_order(body_items)
    body_items = merge_transfer_cards(body_items, width, height)

    time_separators = [
        {"text": item["text"], "position": item_position(item)}
        for item in time_separator_items
    ]

    messages = assign_send_times(
        body_items,
        width,
        reference_date=reference_date,
        receiver=recipient,
        bubble_detections=bubble_detections,
        image_height=height,
    )
    coalesce_adjacent_message_positions(messages, width)
    messages = merge_multiline_messages(messages)
    for message in messages:
        message.pop("_bubble_id", None)
        message.pop("_has_explicit_year", None)

    if debug:
        logger.debug("[OCR] mode={} messages={}", mode, len(messages))
    return {
        "source": source,
        "time_separators": time_separators,
        "messages": messages,
    }


if __name__ == "__main__":
    result = ocr_long_pic(image_path=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261214_234239_413526_2bb5a409\long_images\merged_long_001.jpg",
                          recipient="wengweng",
                          debug=True)
    for c in result["messages"]:
        print(c["sender"],c["timestamp"],c["content"])
