from datetime import date, datetime, timedelta
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from utils.chatbox import find_message_boxes_in_image
from utils.chat_frame import read_image, save_image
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

# 长图切片识别参数（按宽度比例自适应窗口高度，保证单窗接近正常手机屏幕比例）
SLICE_WINDOW_ASPECT = 2.2
SLICE_OVERLAP_ASPECT = 0.45
MIN_SLICE_HEIGHT = 1100
MIN_SLICE_OVERLAP = 240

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
            print(
                f"[OCR MERGE] prev={current['content']!r} next={next_message['content']!r} "
                f"prev_bubble={current_bubble_id!r} next_bubble={next_bubble_id!r} "
                f"same_sender={current['sender'] == next_message['sender']} "
                f"same_timestamp={current['timestamp'] == next_message['timestamp']} "
                f"same_type={current.get('msg_type', 'text') == next_message.get('msg_type', 'text')} "
                f"same_position={same_bubble_position} line_gap={line_gap} "
                f"decision={'merge' if should_merge else 'keep-separate'}"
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
    """
    根据上下文锚点日期推断无年份日期（如 9-28 / 10/9 09:39）的年份：
    - 若没有上下文锚点日期，默认使用 fallback_date.year（未传 reference_date 时为当前系统年份）；
    - 若有上下文锚点日期，默认跟随锚点年份；
    - 仅当出现极端跨年跳变（例如从 12 月跳回 1~2 月 `month_diff < -9`，或从 1~2 月跳到 12 月 `month_diff > 9`）时才减 1 年，
      避免同一年内的正常日期跳跃（如 12 月 -> 9 月 `month_diff = -3`）被误判为跨年回退。
    """
    if anchor_date is None:
        return fallback_date.year

    year = anchor_date.year
    month_diff = month - anchor_date.month
    if month_diff < -9 or month_diff > 9:
        year -= 1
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
            year_i = _infer_short_date_year(month_i, day_i, anchor_date, ref_date)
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
        year_i = _infer_short_date_year(month_i, day_i, anchor_date, ref_date)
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
    header_min_y: float,
    chat_bottom_y: float,
    is_long_image: bool,
    bubble_detections: List[Dict[str, Any]],
    reference_date: Optional[date] = None,
) -> bool:
    """
    判断某条 OCR 文本是否为居中时间分隔线：
    - 常规 parse_timestamp_text 可直接解析；或
    - 处于消息流居中区域且不在气泡内，文本匹配时间/日期+时间格式（如 `10/909:89`、`10/909:39`）。
    """
    in_vertical_range = (
        (item["cy"] > header_min_y)
        if is_long_image
        else (header_min_y < item["cy"] < chat_bottom_y)
    )
    centered = abs(item["cx"] - width / 2) <= width * 0.22
    overlaps_bubble = _overlaps_message_bubble(item, bubble_detections)
    if not (in_vertical_range and centered and not overlaps_bubble):
        return False

    if parse_timestamp_text(item["text"], reference_date=reference_date) is not None:
        return True

    cleaned = re.sub(r"\s+", " ", item["text"].strip())
    return bool(CENTER_TIME_SEP_RE.match(cleaned))

def _reconcile_year_shifts(
    messages: List[Dict[str, Any]],
    debug: bool = False,
    debug_file: str = "",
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
                print(f"[YEAR SHIFT] file={debug_file} idx={idx} {msg['timestamp']} -> {new_ts}")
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
    debug_file: str = "",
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
            print(
                f"[EMOJI FALLBACK] file={debug_file} bubble_id={b_idx} "
                f"color={det.get('color')!r} center=({b_cx:.1f},{b_cy:.1f}) "
                f"content={fallback_text!r}"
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
    debug_file: str = "",
) -> List[Dict[str, Any]]:
    """
    从上到下计算每条消息的发送时间：
    - 遇到时间文本，更新 current_time（并同步后续短日期的参考年份/日期）并跳过该行；
    - 若上方无任何时间锚点，则标记为 '未找到上下文时间'。
    """
    current_time: Optional[str] = None
    active_ref_date: Optional[date] = reference_date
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
            print(
                f"[OCR ASSIGN] file={debug_file} text={text!r} "
                f"center=({cx:.1f},{it['cy']:.1f}) bubble_id={matching_detection_index!r} "
                f"match={match_mode} bubble_color={detection.get('color')!r} "
                f"bubble_box={detection.get('message_box')!r} sender={sender!r} "
                f"timestamp={message['timestamp']!r}"
            )
        messages.append(message)

    return _reconcile_year_shifts(messages, debug=debug, debug_file=debug_file)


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


def _compute_slice_windows(height: int, width: int) -> List[Tuple[int, int]]:
    """按长图高度生成自上而下、带重叠区的切片窗口 [(y1, y2), ...]。"""
    window_h = max(MIN_SLICE_HEIGHT, int(round(width * SLICE_WINDOW_ASPECT)))
    if height <= window_h:
        return [(0, height)]

    overlap_h = max(MIN_SLICE_OVERLAP, int(round(width * SLICE_OVERLAP_ASPECT)))
    step = max(200, window_h - overlap_h)
    windows: List[Tuple[int, int]] = []
    y_start = 0
    while y_start < height:
        y_end = min(height, y_start + window_h)
        windows.append((y_start, y_end))
        if y_end >= height:
            break
        y_start += step
    return windows


def _box_iou_1d(a1: float, a2: float, b1: float, b2: float) -> float:
    inter = max(0.0, min(a2, b2) - max(a1, b1))
    union = max(a2, b2) - min(a1, b1)
    return inter / union if union > 0 else 0.0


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


def _deduplicate_slice_items(
    items: List[Dict[str, Any]],
    width: int,
) -> List[Dict[str, Any]]:
    """合并重叠切片中重复识别出的同一行 OCR 文本框，保留高置信度结果。"""
    if not items:
        return []

    sorted_items = _sort_reading_order(items)
    kept: List[Dict[str, Any]] = []
    max_cy_diff = max(18.0, width * 0.03)
    max_cx_diff = max(30.0, width * 0.08)

    for item in sorted_items:
        l1, t1, r1, b1 = item_bounds(item)
        norm_text = re.sub(r"\s+", "", item["text"])
        duplicate_idx: Optional[int] = None

        for idx, existing in enumerate(kept):
            if abs(item["cy"] - existing["cy"]) > max_cy_diff:
                continue
            if abs(item["cx"] - existing["cx"]) > max_cx_diff:
                continue
            l2, t2, r2, b2 = item_bounds(existing)
            y_iou = _box_iou_1d(t1, b1, t2, b2)
            x_iou = _box_iou_1d(l1, r1, l2, r2)
            existing_norm = re.sub(r"\s+", "", existing["text"])
            same_or_prefix = (
                norm_text == existing_norm
                or (len(norm_text) >= 2 and norm_text in existing_norm)
                or (len(existing_norm) >= 2 and existing_norm in norm_text)
            )
            if (y_iou >= 0.45 and x_iou >= 0.45) or (
                same_or_prefix and y_iou >= 0.35
            ):
                duplicate_idx = idx
                break

        if duplicate_idx is None:
            kept.append(item)
        else:
            existing = kept[duplicate_idx]
            new_rank = (len(norm_text), item["score"])
            old_rank = (len(re.sub(r"\s+", "", existing["text"])), existing["score"])
            if new_rank > old_rank:
                kept[duplicate_idx] = item

    return _sort_reading_order(kept)


def _detect_all_bubbles(
    img: Any,
    width: int,
    height: int,
    is_long_image: bool,
    windows: List[Tuple[int, int]],
    chat_top_ratio: float,
    chat_bottom_ratio: float,
) -> List[Dict[str, Any]]:
    """
    检测整张图片的气泡框。
    长图先执行整图检测，再对各切片子图补充检测并还原全局坐标，防止长图首尾或小气泡漏检。
    """
    bubble_detections = find_message_boxes_in_image(
        img,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        padding_y=MESSAGE_POSITION_PADDING_Y,
    )
    if not (is_long_image and len(windows) > 1):
        return bubble_detections

    extra_bubbles: List[Dict[str, Any]] = []
    num_windows = len(windows)
    for win_idx, (y_start, y_end) in enumerate(windows):
        sub_img = img[y_start:y_end, :]
        sub_h = sub_img.shape[0]
        sub_top_ratio = chat_top_ratio if win_idx == 0 else 0.0
        sub_bottom_ratio = chat_bottom_ratio if win_idx == num_windows - 1 else 1.0
        sub_bubbles = find_message_boxes_in_image(
            sub_img,
            chat_top_ratio=sub_top_ratio,
            chat_bottom_ratio=sub_bottom_ratio,
            padding_y=MESSAGE_POSITION_PADDING_Y,
        )
        for det in sub_bubbles:
            mb = det["message_box"]
            bx = det["box"]
            if win_idx > 0 and mb[1] <= 2:
                continue
            if win_idx < num_windows - 1 and mb[3] >= sub_h - 2:
                continue
            g_mb = [mb[0], mb[1] + y_start, mb[2], mb[3] + y_start]
            g_bx = [bx[0], bx[1] + y_start, bx[2], bx[3] + y_start]
            is_dup = any(
                abs(g_mb[1] - ex["message_box"][1]) < 16
                and abs(g_mb[3] - ex["message_box"][3]) < 16
                and abs(g_mb[0] - ex["message_box"][0]) < 24
                for ex in bubble_detections + extra_bubbles
            )
            if not is_dup:
                copied = dict(det)
                copied["message_box"] = g_mb
                copied["box"] = g_bx
                extra_bubbles.append(copied)

    if extra_bubbles:
        bubble_detections.extend(extra_bubbles)
        bubble_detections.sort(key=lambda d: (d["message_box"][1], d["message_box"][0]))
    return bubble_detections


def parse_chat_paddle27(
    image_path: str,
    reference_date: Optional[date] = None,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    针对聊天长图（以及普通单屏截图）的顺序 OCR 解析函数。
    参数与返回结构与 ocr_Chat.parse_chat_paddle27 保持一致。
    """
    try:
        img = read_image(image_path)
    except ValueError as exc:
        raise FileNotFoundError(f"无法读取图片: {image_path}") from exc

    height, width, _ = img.shape
    file_name = Path(image_path).name

    is_long_image = height > width * 2.6
    single_screen_h = width * 2.16
    if is_long_image:
        header_min_y = 0.05 * single_screen_h
        header_max_y = 0.14 * single_screen_h
        default_body_min_y = 0.11 * single_screen_h
        bottom_bar_h = 0.09 * single_screen_h
        chat_bottom_y = float(height) - bottom_bar_h
        bottom_input_guard_y = float(height) - 0.095 * single_screen_h
    else:
        header_min_y = 0.05 * height
        header_max_y = 0.14 * height
        default_body_min_y = 0.11 * height
        bottom_bar_h = 0.10 * height
        chat_bottom_y = float(height) - bottom_bar_h
        bottom_input_guard_y = 0.90 * height

    chat_top_ratio = max(0.01, min(0.10, header_max_y / max(1.0, float(height))))
    chat_bottom_ratio = max(0.90, min(0.995, chat_bottom_y / max(1.0, float(height))))

    windows = _compute_slice_windows(height, width)
    bubble_detections = _detect_all_bubbles(
        img=img,
        width=width,
        height=height,
        is_long_image=is_long_image,
        windows=windows,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
    )

    if debug:
        source_path = Path(image_path)
        debug_path = source_path.with_name(
            f"{source_path.stem}_debug{source_path.suffix or '.jpg'}"
        )
        print(
            f"[OCR SLICE PLAN] file={file_name} size=({width}x{height}) "
            f"is_long={is_long_image} slices={len(windows)} windows={windows!r}"
        )
        for bubble_id, detection in enumerate(bubble_detections):
            print(
                f"[OCR BUBBLE] file={file_name} id={bubble_id} "
                f"color={detection.get('color')!r} "
                f"message_box={detection.get('message_box')!r} "
                f"box={detection.get('box')!r}"
            )

    frame_index, timestamp_seconds = parse_frame_filename(file_name)
    source = {
        "file_name": file_name,
        "platform": "wechat",
        "width": width,
        "height": height,
        "frame_index": frame_index,
        "timestamp_seconds": timestamp_seconds,
    }

    raw_slice_items: List[Dict[str, Any]] = []
    for slice_index, (y_start, y_end) in enumerate(windows):
        slice_img = img[y_start:y_end, :]
        result = run_ocr_raw(slice_img, cls=True)
        for page_index, page in enumerate(result or []):
            if not page:
                if debug:
                    print(
                        f"[OCR] file={file_name} slice={slice_index} "
                        f"y=({y_start},{y_end}) page={page_index} empty"
                    )
                continue
            for box_index, (box, (raw_text, score)) in enumerate(page):
                raw_text = str(raw_text)
                text = raw_text.strip()
                global_box = [[pt[0], pt[1] + y_start] for pt in box]
                if not text:
                    if debug:
                        print(
                            f"[OCR BOX] file={file_name} slice={slice_index} "
                            f"page={page_index} box={box_index} raw={raw_text!r} "
                            f"ignored=empty score={float(score):.4f} "
                            f"coords={global_box!r}"
                        )
                    continue
                normalized_text = normalize_wechat_fixed_message(text)
                if debug:
                    print(
                        f"[OCR BOX] file={file_name} slice={slice_index} "
                        f"page={page_index} box={box_index} raw={raw_text!r} "
                        f"normalized={normalized_text!r} score={float(score):.4f} "
                        f"coords={global_box!r}"
                    )
                cx, cy = box_center(global_box)
                raw_slice_items.append({
                    "box": global_box,
                    "text": normalized_text,
                    "score": float(score),
                    "cx": cx,
                    "cy": cy,
                })

    items = _deduplicate_slice_items(raw_slice_items, width)
    if debug:
        print(
            f"[OCR SLICE MERGE] file={file_name} "
            f"raw_boxes={len(raw_slice_items)} deduplicated={len(items)}"
        )

    if not items:
        if debug:
            print(f"[OCR SUMMARY] file={file_name} usable_text_boxes=0")
            print(f"[OCR DEBUG IMAGE] file={file_name} path={debug_path}")
            save_image(img, debug_path)
        return {"source": source, "time_separators": [], "messages": []}

    # 1. 接收人（顶部标题栏居中）
    header_items = [
        it for it in items
        if header_min_y <= it["cy"] <= header_max_y
        and 0.30 * width <= it["cx"] <= 0.70 * width
    ]
    receiver_candidates = [
        it for it in header_items
        if parse_timestamp_text(it["text"], reference_date=reference_date) is None
        and not is_wechat_fixed_message(it["text"])
    ]
    receiver_candidates.sort(key=lambda x: abs(x["cx"] - width * 0.5))
    receiver_item = receiver_candidates[0] if receiver_candidates else None
    receiver = receiver_item["text"] if receiver_item else None
    if debug:
        print(
            f"[OCR RECEIVER] file={file_name} header_items="
            f"{[(it['text'], round(it['cx'], 1), round(it['cy'], 1), is_wechat_fixed_message(it['text'])) for it in header_items]!r} "
            f"candidates={[(it['text'], round(it['cx'], 1), round(it['cy'], 1)) for it in receiver_candidates]!r} "
            f"selected={receiver!r}"
        )

    # 2. 过滤顶部状态栏与底部输入栏，按垂直坐标从上到下排序
    body_min_y = default_body_min_y
    if receiver_item is not None:
        body_min_y = max(body_min_y, receiver_item["cy"] + 12.0)
    has_receiver_anchor = receiver_item is not None

    time_separator_items = [
        item for item in items
        if _is_centered_time_separator_candidate(
            item=item,
            width=width,
            header_min_y=header_min_y,
            chat_bottom_y=chat_bottom_y,
            is_long_image=is_long_image,
            bubble_detections=bubble_detections,
            reference_date=reference_date,
        )
    ]
    if debug:
        for item in items:
            if item not in time_separator_items and re.search(r"[:：/]|月", item["text"]):
                parsed_time = parse_timestamp_text(item["text"], reference_date=reference_date)
                in_vertical_range = (
                    (item["cy"] > header_min_y)
                    if is_long_image
                    else (header_min_y < item["cy"] < chat_bottom_y)
                )
                centered = abs(item["cx"] - width / 2) <= width * 0.22
                overlaps_bubble = _overlaps_message_bubble(item, bubble_detections)
                if not in_vertical_range:
                    skip_reason = "vertical_out_of_range"
                elif not centered:
                    skip_reason = "offset_too_wide"
                elif overlaps_bubble:
                    skip_reason = "overlaps_bubble"
                elif parsed_time is None:
                    skip_reason = "parsed_none"
                else:
                    skip_reason = "other_filter"
                print(
                    f"[TIME SEP SKIP] file={file_name} text={item['text']!r} "
                    f"reason={skip_reason} center=({item['cx']:.1f},{item['cy']:.1f})"
                )

    time_separator_item_ids = {id(item) for item in time_separator_items}
    for item in time_separator_items:
        item["_is_time_separator"] = True

    body_items = [
        it for it in items
        if (
            (it["cy"] > body_min_y or id(it) in time_separator_item_ids)
            and (
                is_long_image
                or has_receiver_anchor
                or it["cy"] > header_max_y
                or is_wechat_fixed_message(it["text"])
                or _overlaps_message_bubble(it, bubble_detections)
                or id(it) in time_separator_item_ids
            )
            and (
                (not is_long_image and it["cy"] < bottom_input_guard_y)
                or (is_long_image and it["cy"] < chat_bottom_y)
                or _overlaps_message_bubble(it, bubble_detections)
                or id(it) in time_separator_item_ids
            )
            and "hold to convert" not in it["text"].lower()
            and it["text"].strip() not in {"按住说话", "Hold to talk"}
            and not is_left_avatar_label(it, width, bubble_detections)
        )
    ]
    if debug:
        print(
            f"[OCR BODY] file={file_name} body_min_y={body_min_y:.1f} "
            f"items={[(it['text'], round(it['cy'], 1)) for it in body_items]!r}"
        )

    media_items = detect_media_bubbles(
        img,
        items,
        header_bottom_y=body_min_y,
        chat_bottom_y=chat_bottom_y,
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
        header_bottom_y=body_min_y,
        chat_bottom_y=chat_bottom_y,
        debug=debug,
        debug_file=file_name,
    )
    body_items = _sort_reading_order(body_items)
    body_items = merge_transfer_cards(body_items, width, height)

    time_separators = [
        {"text": item["text"], "position": item_position(item)}
        for item in time_separator_items
    ]
    if debug:
        print(
            f"[OCR TIME SEPARATORS] file={file_name} "
            f"items={[(item['text'], round(item['cy'], 1)) for item in time_separator_items]!r}"
        )

    # 3. 顺序分配发送时间与兜底标记
    messages = assign_send_times(
        body_items,
        width,
        reference_date=reference_date,
        receiver=receiver,
        bubble_detections=bubble_detections,
        image_height=height,
        debug=debug,
        debug_file=file_name,
    )
    coalesce_adjacent_message_positions(messages, width)
    messages = merge_multiline_messages(messages, debug=debug)
    for message in messages:
        message.pop("_bubble_id", None)
        message.pop("_has_explicit_year", None)

    if debug:
        print(f"[OCR MESSAGES] file={file_name} count={len(messages)}")
        for message_index, message in enumerate(messages):
            print(
                f"[OCR MESSAGE] index={message_index} sender={message['sender']!r} "
                f"timestamp={message['timestamp']!r} content={message['content']!r} "
                f"position={message['position']!r}"
            )
        print(f"[OCR DEBUG IMAGE] file={file_name} path={debug_path}")
        debug_image = img.copy()
        for message in messages:
            x, y, box_width, box_height = message["position"]
            cv2.rectangle(
                debug_image,
                (x, y),
                (x + max(0, box_width - 1), y + max(0, box_height - 1)),
                (0, 0, 255),
                2,
            )
        save_image(debug_image, debug_path)

    return {
        "source": source,
        "time_separators": time_separators,
        "messages": messages,
    }


if __name__ == "__main__":
    img_path = Path(r"F:\video_ocr\artifacts\testmerg\test_output\merged_long.jpg")
    #img_path = Path(r"F:\video_ocr\artifacts\middle.jpg")
    res = parse_chat_paddle27(str(img_path), debug=True)

    for message in res.get("messages", []):
        timestamp = message.get("timestamp", "")
        sender = message.get("sender", "未识别")
        content = message.get("content", "")
        print(f"[{timestamp}] {sender}: {content}")
