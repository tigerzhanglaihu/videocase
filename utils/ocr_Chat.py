from datetime import date, datetime, timedelta
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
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
# 4. 斜杠/横线日期 + 时间: 10/9 10:17 / 2025-11-10 19:46
SLASH_DATE_TIME_RE = re.compile(
    # Lazy month/day capture lets glued OCR such as "10/909:46" split as
    # 10/9 + 09:46 instead of the invalid 10/90 + 9:46.
    r"^(\d{1,4})[/-](\d{1,2}?)(?:[/-](\d{1,4}))?\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?)$"
)
TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
TIME_PARTS_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
FRAME_FILENAME_RE = re.compile(r"^frame_(\d+)_(\d+(?:\.\d+)?)s$")

HEADER_MIN_Y_RATIO = 0.05
HEADER_MAX_Y_RATIO = 0.14
BODY_MIN_Y_RATIO = 0.11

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
    item: Dict[str, Any], bubble_detections: List[Dict[str, Any]],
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
    detection: Dict[str, Any], width: int, receiver: Optional[str],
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

        # Detected bubble boundaries are authoritative. The line-gap fallback is
        # only for OCR items that could not be assigned to any detected bubble.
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


def format_timestamp(target_date: date, time_text: str) -> Optional[str]:
    """Format a valid date and time as YYYY-MM-DD HH:mm:ss."""
    match = TIME_PARTS_RE.match(time_text)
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


def parse_timestamp_text(
    text: str,
    reference_date: Optional[date] = None,
) -> Optional[str]:
    """
    识别常见聊天时间戳并返回标准化字符串；无法识别则返回 None。
    """
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return None

    ref_date = reference_date or date.today()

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
        year_i = int(year_str) if year_str else ref_date.year
        if year_i < 100:
            year_i += 2000
        try:
            target_day = date(year_i, month_i, day_i)
        except ValueError:
            return None
        return format_timestamp(target_day, time_str)

    # 3) 相对日期（Today / Yesterday / 今天 / 昨天）
    m = REL_DATE_TIME_RE.match(cleaned)
    if m:
        rel_word, time_str = m.groups()
        rel_lower = rel_word.lower()
        if rel_lower in ("yesterday", "昨天"):
            target_day = ref_date - timedelta(days=1)
        else:
            target_day = ref_date
        return format_timestamp(target_day, time_str)

    # 4) 斜杠/横线日期时间。支持 YYYY-MM-DD 和 MM/DD 两种顺序。
    m = SLASH_DATE_TIME_RE.match(cleaned)
    if m:
        first, second, third, time_str = m.groups()
        if third and len(first) == 4:
            year_i, month_i, day_i = int(first), int(second), int(third)
        elif third:
            month_i, day_i, year_i = int(first), int(second), int(third)
            if year_i < 100:
                year_i += 2000
        else:
            month_i, day_i, year_i = int(first), int(second), ref_date.year
        try:
            target_day = date(year_i, month_i, day_i)
        except ValueError:
            return None
        return format_timestamp(target_day, time_str)

    # 5) 纯时分秒，使用调用方提供的日期或当天日期。
    if TIME_ONLY_RE.match(cleaned):
        return format_timestamp(ref_date, cleaned)

    return None


def merge_transfer_cards(
    body_items: List[Dict[str, Any]],
    width: int,
    ref_height: int,
) -> List[Dict[str, Any]]:
    """合并金额及其附近的转账状态/类型 OCR 行。"""
    merged: List[Dict[str, Any]] = []
    used = set()
    max_dy = 0.10 * ref_height
    max_dx = 0.22 * width

    for i, item in enumerate(body_items):
        if i in used:
            continue

        amount_match = AMOUNT_RE.match(re.sub(r"\s+", "", item["text"]))
        if not amount_match:
            merged.append(item)
            used.add(i)
            continue

        # 付款卡片的金额是稳定锚点；只收集同一侧、相邻且带有转账词的行。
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

    return sorted(merged, key=lambda item: item["cy"])


def detect_media_bubbles(
    img: Any,
    items: List[Dict[str, Any]],
    *,
    ref_height: int,
    top_margin_y: float,
    bottom_cutoff_y: float,
) -> List[Dict[str, Any]]:
    """Detect likely rectangular image/video thumbnails and retain their bounds."""
    _, width = img.shape[:2]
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
    min_h, max_h = 0.08 * ref_height, 0.42 * ref_height
    for contour in contours:
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if not (min_w <= box_w <= max_w and min_h <= box_h <= max_h):
            continue
        cy = y + box_h / 2.0
        if not (top_margin_y < cy < bottom_cutoff_y):
            continue

        cx = x + box_w / 2.0
        sender = "me" if cx > width * 0.5 else "other"
        contained = [
            item for item in items
            if x <= item["cx"] <= x + box_w and y <= item["cy"] <= y + box_h
        ]
        duration = next((
            match.group(1).strip()
            for item in contained
            if (match := VIDEO_DURATION_RE.match(item["text"].strip()))
        ), None)
        # Avoid interpreting ordinary text bubbles as media thumbnails.
        meaningful_text = [
            item["text"].strip() for item in contained
            if not VIDEO_DURATION_RE.match(item["text"].strip())
            and len(item["text"].strip()) >= 6
            and not item["text"].strip().replace(".", "", 1).isdigit()
        ]
        if meaningful_text:
            continue

        bbox = [x, y, x + box_w, y + box_h]
        # RETR_LIST can return nested contours for one thumbnail; keep the largest match.
        duplicate = next((
            media for media in media_items
            if abs(media["cx"] - cx) < 0.08 * width
            and abs(media["cy"] - cy) < 0.06 * ref_height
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


def assign_send_times(
    raw_items: List[Dict[str, Any]],
    width: int,
    reference_date: Optional[date] = None,
    receiver: Optional[str] = None,
    edge_detections: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    bubble_detections: Optional[List[Dict[str, Any]]] = None,
    image_height: Optional[int] = None,
    break_ys: Optional[List[int]] = None,
    debug: bool = False,
    debug_file: str = "",
) -> List[Dict[str, Any]]:
    """
    从上到下计算每条消息的发送时间：
    - 遇到时间文本，更新 current_time 并跳过该行；
    - 若上方无任何时间锚点，则标记为 '未找到上下文时间'。
    """
    current_time: Optional[str] = None
    messages: List[Dict[str, Any]] = []
    sorted_breaks = sorted(set(break_ys or []))
    break_index = 0

    for it in raw_items:
        while break_index < len(sorted_breaks) and it["cy"] >= sorted_breaks[break_index]:
            current_time = None
            break_index += 1
        text = it["text"]
        cx = it["cx"]

        if it.get("_is_time_separator"):
            parsed_time = parse_timestamp_text(text, reference_date=reference_date)
            if parsed_time is not None:
                current_time = parsed_time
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
        else:
            for edge in ("top", "bottom"):
                detection = edge_detections.get(edge) if edge_detections else None
                if detection is None:
                    continue
                x1, y1, x2, y2 = detection["box"]
                if y1 <= it["cy"] < y2:
                    position = [
                        round(x1),
                        round(y1),
                        max(0, round(x2) - round(x1)),
                        max(0, round(y2) - round(y1)),
                    ]
                    break
        if is_system_notice:
            sender = "系统"
        elif sender_detection is not None:
            sender = _sender_from_bubble(sender_detection, width, receiver)
        else:
            sender = "我" if cx > width * 0.5 else (receiver or "未识别")
        message = {
            "sender": sender,
            "timestamp": current_time if current_time is not None else FALLBACK_TIME_LABEL,
            "message_time": current_time,
            "time_status": "RECOGNIZED" if current_time is not None else "UNKNOWN",
            "time_source": "date_separator" if current_time is not None else None,
            "content": text,
            "position": position,
            "msg_type": msg_type,
            "_bubble_id": matching_detection_index,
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

    return messages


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


def parse_chat_paddle27(
    image_path: str,
    reference_date: Optional[date] = None,
    debug: bool = False,
    break_ys: Optional[List[int]] = None,
) -> Dict[str, Any]:
    try:
        img = read_image(image_path)
    except ValueError as exc:
        raise FileNotFoundError(f"无法读取图片: {image_path}") from exc

    height, width, _ = img.shape
    ref_height = min(height, int(round(width * 2.2)))
    top_margin_y = HEADER_MAX_Y_RATIO * ref_height
    bottom_cutoff_y = height - 0.10 * ref_height
    bubble_detections = find_message_boxes_in_image(
        img,
        chat_top_ratio=(0.08 * ref_height) / height,
        chat_bottom_ratio=1.0 - (0.08 * ref_height) / height,
        padding_y=MESSAGE_POSITION_PADDING_Y,
    )
    if debug:
        source_path = Path(image_path)
        debug_path = source_path.with_name(
            f"{source_path.stem}_debug{source_path.suffix or '.jpg'}"
        )
    file_name = Path(image_path).name
    if debug:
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
    result = run_ocr_raw(img, cls=True)

    items: List[Dict[str, Any]] = []
    for page_index, page in enumerate(result or []):
        if not page:
            if debug:
                print(f"[OCR] file={file_name} page={page_index} empty")
            continue
        for box_index, (box, (raw_text, score)) in enumerate(page):
            raw_text = str(raw_text)
            text = raw_text.strip()
            if not text:
                if debug:
                    print(
                        f"[OCR BOX] file={file_name} page={page_index} "
                        f"box={box_index} raw={raw_text!r} ignored=empty "
                        f"score={float(score):.4f} "
                        f"coords={box!r}"
                    )
                continue
            normalized_text = normalize_wechat_fixed_message(text)
            if debug:
                print(
                    f"[OCR BOX] file={file_name} page={page_index} box={box_index} "
                    f"raw={raw_text!r} normalized={normalized_text!r} "
                    f"score={float(score):.4f} coords={box!r}"
                )
            text = normalized_text
            cx, cy = box_center(box)
            items.append({
                "box": box,
                "text": text,
                "score": float(score),
                "cx": cx,
                "cy": cy,
            })

    if not items:
        if debug:
            print(f"[OCR SUMMARY] file={file_name} usable_text_boxes=0")
            print(f"[OCR DEBUG IMAGE] file={file_name} path={debug_path}")
            save_image(img, debug_path)
        return {"source": source, "messages": []}

    # 1. 接收人（顶部标题栏居中）
    header_items = [
        it for it in items
        if HEADER_MIN_Y_RATIO * ref_height <= it["cy"] <= HEADER_MAX_Y_RATIO * ref_height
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
    body_min_y = BODY_MIN_Y_RATIO * ref_height
    if receiver_item is not None:
        body_min_y = max(body_min_y, receiver_item["cy"] + 12.0)
    has_receiver_anchor = receiver_item is not None
    time_separator_items = []
    for item in items:
        parsed_time = parse_timestamp_text(item["text"], reference_date=reference_date)
        in_vertical_range = 0.06 * ref_height < item["cy"] < bottom_cutoff_y
        centered = abs(item["cx"] - width / 2) <= width * 0.20
        overlaps_bubble = _overlaps_message_bubble(item, bubble_detections)
        is_time_separator = (
            parsed_time is not None
            and in_vertical_range
            and centered
            and not overlaps_bubble
        )
        if is_time_separator:
            time_separator_items.append(item)
        elif debug and re.search(r"[:：/]|月", item["text"]):
            if parsed_time is None:
                skip_reason = "parsed_none"
            elif not in_vertical_range:
                skip_reason = "vertical_out_of_range"
            elif not centered:
                skip_reason = "offset_too_wide"
            elif overlaps_bubble:
                skip_reason = "overlaps_bubble"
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
                has_receiver_anchor
                or it["cy"] > top_margin_y
                or is_wechat_fixed_message(it["text"])
                or _overlaps_message_bubble(it, bubble_detections)
                or id(it) in time_separator_item_ids
            )
            and (
                it["cy"] < bottom_cutoff_y
                or _overlaps_message_bubble(it, bubble_detections)
                or id(it) in time_separator_item_ids
            )
            and "hold to convert" not in it["text"].lower()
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
        ref_height=ref_height,
        top_margin_y=top_margin_y,
        bottom_cutoff_y=bottom_cutoff_y,
    )
    for media in media_items:
        x1, y1, x2, y2 = media["bbox"]
        body_items = [
            item for item in body_items
            if not (x1 <= item["cx"] <= x2 and y1 <= item["cy"] <= y2)
        ]
    body_items.extend(media_items)
    body_items.sort(key=lambda x: x["cy"])
    body_items = merge_transfer_cards(body_items, width, ref_height)

    time_separators = [
        {"text": item["text"], "position": item_position(item)}
        for item in time_separator_items
    ]
    if debug:
        print(
            f"[OCR TIME SEPARATORS] file={file_name} "
            f"items={[(item['text'], round(item['cy'], 1)) for item in time_separator_items]!r}"
        )

    # 3. 分配发送时间与兜底标记
    messages = assign_send_times(
        body_items,
        width,
        reference_date=reference_date,
        receiver=receiver,
        bubble_detections=bubble_detections,
        image_height=height,
        break_ys=break_ys,
        debug=debug,
        debug_file=file_name,
    )
    coalesce_adjacent_message_positions(messages, width)
    messages = merge_multiline_messages(messages, debug=debug)
    for message in messages:
        message.pop("_bubble_id", None)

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
    '''
    img_folder = Path(
        r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261123_210223_395528_7f298a86\keyframes"
    )
    # 常见图片后缀，按需增删
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    if not img_folder.exists():
        raise FileNotFoundError(f"目录不存在: {img_folder}")

    for img_path in img_folder.iterdir():
        if not (img_path.is_file() and img_path.suffix.lower() in exts):
            continue

        print(f"\n=== 处理文件: {img_path.name} ===")
        res = parse_chat_paddle27(str(img_path), debug=True)
        print(res)

        print("\n还原的聊天记录：")
        for message in res.get("messages", []):
            timestamp = message.get("timestamp", "")
            sender = message.get("sender", "未识别")
            content = message.get("content", "")
            print(f"[{timestamp}] {sender}: {content}")
    '''
    img_path = Path(r"F:\video_ocr\artifacts\middle.jpg")
    res = parse_chat_paddle27(str(img_path), debug=True)

    for message in res.get("messages", []):
        timestamp = message.get("timestamp", "")
        sender = message.get("sender", "未识别")
        content = message.get("content", "")
        print(f"[{timestamp}] {sender}: {content}")
