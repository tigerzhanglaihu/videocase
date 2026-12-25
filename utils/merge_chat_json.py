"""长图确定聊天主线，截图补充发送时间并核对分段重叠。

正式业务通过 ``ChatJsonMerger.merge()`` 在内存中传递 OCR 结果；
Debug 模式只额外保存中间 JSON，不作为业务依赖。
"""

from __future__ import annotations

import json
from copy import deepcopy
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from loguru import logger

UNKNOWN = "未找到上下文时间"
MISSING = {"", UNKNOWN, "unknown", "none", "null", "未知", "未识别", "未识别到时间", "未知时间"}
WEAK_SENDER = MISSING | {"未知发送人", "未识别发送人"}

# 需要进入 conflicts 的异常状态。
CONFLICT_STATUSES = {"original_conflict", "time_conflict", "context_conflict", "order_conflict"}

_WEIGHT_EXACT = 1.0
_WEIGHT_NORMALIZED = 0.98
_SHORT_TEXT_MAX = 3
_EDIT_DISTANCE_LENGTH_MAX = 7
_FUZZY_MIN_SIMILARITY = 0.85
_STRONG_ANCHOR_MIN_LENGTH = 8

# OCR 有时会把时间分隔符误识别成消息，这类文本不能作为聊天消息插入。
_TIME_TEXT_RE = re.compile(
    r"^(?:"
    r"[A-Za-z]{3}\.?\d{1,2}\.?\d{4}\d{1,2}:\d{2}"
    r"|\d{4}[-/年.]\d{1,2}[-/月.]\d{1,2}日?\d{1,2}:\d{2}"
    r"|\d{1,2}[/月.-]\d{1,2}日?\d{1,2}:\d{2}"
    r"|\d{1,2}:\d{2}"
    r")$"
)


def clean(value: Any) -> str:
    """生成比较用的副本，保留大小写、标点、数字和词间空格。"""
    text = unicodedata.normalize("NFC", str(value or ""))
    return " ".join(text.replace("\u200b", "").replace("\n", "").replace("\r", "").split())


def clock(raw: Any) -> str | None:
    """把完整的“日期 + 时分”解析为统一格式，其余返回 None。"""
    text = clean(raw)
    if not re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d(:\d\d)?", text):
        return None
    try:
        return datetime.fromisoformat(text).isoformat(" ")
    except ValueError:
        return None


def y_pos(message: dict[str, Any]) -> float | None:
    position = message.get("position")
    if isinstance(position, (list, tuple)) and len(position) >= 2 and isinstance(position[1], (int, float)):
        return float(position[1])
    return None


def nearest_separator(record: dict[str, Any], message: dict[str, Any]) -> dict[str, Any] | None:
    """返回同一张图片中位于消息上方的最近时间分隔符。"""
    y = y_pos(message)
    if y is None:
        return None
    above = [item for item in record.get("time_separators") or []
             if y_pos(item) is not None and y_pos(item) < y]
    return max(above, key=y_pos) if above else None


def stamp_evidence(timestamp: str | None, separator: dict[str, Any] | None) -> str:
    """核对能明确读出的日期和时分，绝不从录屏秒数构造时间。"""
    if not timestamp:
        return "no_full_time"
    if not separator:
        return "ocr_only"
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(separator.get("text", ""))))
    # 兼容 Oct22,202510:42 和 2025-10-22 10:42。
    parts = re.fullmatch(r"([A-Za-z]{3})(\d{1,2}),?(\d{4})(\d{1,2}):(\d\d)(?::\d\d)?", text)
    months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    if parts and parts[1].lower() in months:
        month, day, year, hour, minute = parts.groups()
        data = (int(year), months.index(month.lower()) + 1, int(day), int(hour), int(minute))
    else:
        parts = re.fullmatch(r"(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})日?T?(\d\d):(\d\d)(?::\d\d)?", text)
        if not parts:
            # 如 10/910:01。只核对可见部分，不得据此声称年份已证实。
            short = re.fullmatch(r"(\d{1,2})[/月.-](\d{1,2})日?(\d\d):(\d\d)", text)
            if short:
                parsed = datetime.fromisoformat(timestamp)
                if tuple(map(int, short.groups())) != (parsed.month, parsed.day, parsed.hour, parsed.minute):
                    return "separator_conflict"
                return "year_not_shown"
            hour_minute = re.fullmatch(r"(\d{1,2}):(\d\d)", text)
            if hour_minute:
                parsed = datetime.fromisoformat(timestamp)
                visible = (int(hour_minute[1]), int(hour_minute[2]))
                return "date_not_shown" if visible == (parsed.hour, parsed.minute) else "separator_conflict"
            return "separator_unverified"
        data = tuple(map(int, parts.groups()))
    parsed = datetime.fromisoformat(timestamp)
    expected = (parsed.year, parsed.month, parsed.day, parsed.hour, parsed.minute)
    return "separator_confirmed" if data == expected else "separator_conflict"


@dataclass
class Row:
    """一行消息及其匹配所需的比较信息。"""

    raw: dict[str, Any]
    key: tuple | None
    length: int
    time: str | None
    refs: list[dict[str, Any]]
    separator: dict[str, Any] | None


def rows(record: dict[str, Any], file_id: str) -> list[Row]:
    """把一张图片的 OCR 结果转换成按阅读顺序排列的行。"""
    source = record.get("source") or {}
    data = list(enumerate(record.get("messages") or [], 1))
    if all(y_pos(message) is not None for _, message in data):
        data.sort(key=lambda item: y_pos(item[1]))
    result: list[Row] = []
    for number, message in data:
        sender, body = clean(message.get("sender")), clean(message.get("content"))
        kind = clean(message.get("msg_type") or "text").lower()
        key = (sender, kind, body) if sender.lower() not in WEAK_SENDER and body else None
        is_text = kind == "text" and not re.fullmatch(r"\[.{1,30}\]", body)
        chars = [char for char in body if char.isalnum()] if is_text and key else []
        size = len(chars) if len(set(chars)) >= 3 else min(3, len(chars))
        ref = {
            "file_id": file_id,
            "file_name": source.get("file_name", ""),
            "message_no": number,
            "position": message.get("position"),
            "timestamp": message.get("timestamp"),
        }
        if message.get("source_file"):
            ref["source_file"] = message["source_file"]
        result.append(Row(message, key, size, clock(message.get("timestamp")), [ref],
                          nearest_separator(record, message)))
    return result


def reconcile_short_years(sequence: list[Row]) -> None:
    """按阅读顺序校正短日期年份，保留原始 OCR 和明确写出的年份。"""
    upper = date.today().isoformat()
    limits: dict[int, str] = {}
    for index in reversed(range(len(sequence))):
        row = sequence[index]
        evidence = stamp_evidence(row.time, row.separator)
        if evidence == "separator_confirmed":
            upper = min(upper, row.time[:10])
        elif evidence == "year_not_shown":
            limits[index] = upper

    previous = None
    for index, row in enumerate(sequence):
        if not row.time:
            continue
        if previous and index in limits and row.time[:10] < previous[:10]:
            # 只修复日期回退，同一天的时分倒序不能被解释为跨年。
            year = int(previous[:4]) + int(row.time[5:10] < previous[5:10])
            candidate = clock(f"{year:04d}{row.time[4:]}")
            if candidate and previous <= candidate and candidate[:10] <= limits[index]:
                row.time = candidate
        previous = row.time


def overlap(prev: list[Row], cur: list[Row], confirmed_pairs: set = frozenset()) -> int:
    """仅折叠相邻长图的尾首重叠，时间或源帧相同提供额外佐证。"""
    left, right = [row.key for row in prev], [row.key for row in cur]
    for size in range(min(len(left), len(right)), 1, -1):
        if left[-size] != right[0] or left[-size:] != right[:size] or None in right[:size]:
            continue
        if max(row.length for row in cur[:size]) < 8:
            continue
        if any(sum(xs[i:i + size] == right[:size] for i in range(len(xs) - size + 1)) != 1
               for xs in (left, right)):
            continue
        pairs = list(zip(prev[-size:], cur[:size]))
        if any(a.time and b.time and a.time != b.time for a, b in pairs):
            continue
        if any((a.time and a.time == b.time) or
               (a.raw.get("source_file") and a.raw["source_file"] == b.raw.get("source_file"))
               for a, b in pairs):
            return size
    # 单条短文本仅在截图同时证实该条和下一条的顺序、内容及时间时折叠。
    if prev and len(cur) >= 2 and prev[-1].length >= 4 and left[-1] == right[0]:
        last, first, following = prev[-1], cur[0], cur[1]
        if (left.count(last.key) == right.count(last.key) == 1
                and clean(first.raw.get("timestamp")).lower() in MISSING and not first.separator
                and (last.key, last.time, following.key, following.time) in confirmed_pairs):
            return 1
    return 0


def make_mainline(
    files: list[tuple[str, dict[str, Any]]],
    confirmed_pairs: set = frozenset(),
) -> tuple[list[Row], list[tuple[int, int]], dict[str, range]]:
    """按文件顺序拼接长图，折叠重叠并记录每张长图覆盖的区间。"""
    mainline: list[Row] = []
    groups: list[int] = []
    spans: dict[str, range] = {}
    previous: list[Row] = []
    for file_id, record in files:
        current = rows(record, file_id)
        folded = overlap(previous, current, confirmed_pairs)
        start = len(mainline) - folded
        if not folded:
            groups.append(start)
        for offset in range(folded):
            old, new = mainline[start + offset], current[offset]
            use_new = (not old.time and new.time
                       and clean(old.raw.get("timestamp")).lower() in MISSING)
            keep = new if use_new else old
            mainline[start + offset] = Row(keep.raw, keep.key, keep.length, keep.time,
                                           old.refs + new.refs, keep.separator)
        mainline.extend(current[folded:])
        spans[file_id] = range(start, len(mainline))
        previous = current
    groups.append(len(mainline))
    return mainline, list(zip(groups, groups[1:])), spans


def resolve(
    row: Row,
    hits: list[dict[str, Any]],
    ambiguous: bool,
    require_separator: bool,
) -> tuple[str, str | None]:
    """判定一条主线消息的时间状态与可补时间。"""
    times = {hit["time"] for hit in hits if hit["time"]}
    if row.time:
        return ("original_conflict" if times - {row.time} else "original"), None
    if clean(row.raw.get("timestamp")).lower() not in MISSING:
        return "partial_or_invalid_A", None
    if not hits:
        return ("ambiguous" if ambiguous else "unmatched"), None
    if not times:
        return "matched_no_time", None
    if len(times) != 1 or any(hit["evidence"] == "separator_conflict" for hit in hits):
        return "time_conflict", None
    if any(hit["context_conflict"] and hit["time"] for hit in hits):
        return "context_conflict", None
    if require_separator and not any(hit["evidence"] == "separator_confirmed" for hit in hits):
        return "unverified_time", None
    return "filled_from_frame", next(iter(times))


def check_order(mainline: list[Row], statuses: list[str], proposals: list[str | None]) -> None:
    """检查同一段空缺内的候选以及两端最近的原始时间，只报告不移动消息。"""
    bad: set[int] = set()
    for indices, pick in ((range(len(mainline)), max), (reversed(range(len(mainline))), min)):
        bound = None
        for index in indices:
            if mainline[index].time:
                bound = mainline[index].time
            elif proposals[index]:
                proposal = proposals[index]
                if bound and pick(bound, proposal) != proposal:
                    bad.add(index)
                bound = pick(bound or proposal, proposal)
    for index in bad:
        statuses[index], proposals[index] = "order_conflict", None


def context_bridge(
    anchor: Row,
    first: Row,
    candidates: list[list[dict[str, Any]]],
    secondary: dict[str, list[Row]],
) -> str | None:
    """允许上一段末句被截短、下一段首句末尾有 OCR 差异，仍须有连续精确匹配。"""
    for offset, matches in enumerate(candidates):
        for hit in matches:
            if hit["context_conflict"] or hit["matched_run"] < 2 or hit["separator"]:
                continue
            frame_rows = secondary[hit["file_id"]]
            position = next(k for k, row in enumerate(frame_rows)
                            if row.refs[0]["message_no"] == hit["message_no"])
            if offset:
                if position == 0 or first.length < 8 or not frame_rows[position - 1].key:
                    continue
                if first.key[:2] != frame_rows[position - 1].key[:2]:
                    continue
                if first.key[2][:8] != frame_rows[position - 1].key[2][:8]:
                    continue
            indices = [k for k, row in enumerate(frame_rows)
                       if row.key and row.key[:2] == anchor.key[:2]
                       and row.key[2].startswith(anchor.key[2])]
            if len(indices) != 1 or indices[0] >= position - offset:
                continue
            if all(not row.separator and row.time in (None, anchor.time)
                   for row in frame_rows[indices[0]:position]):
                return hit["file_id"]
    return None


def inherit_context(
    mainline: list[Row],
    groups: list[tuple[int, int]],
    hits: list[list[dict[str, Any]]],
    secondary: dict[str, list[Row]],
    statuses: list[str],
    proposals: list[str | None],
) -> dict[int, dict[str, Any]]:
    """仅在同一张截图跨过两段长图接缝时，延续上一段的上下文时间。"""
    sources: dict[int, dict[str, Any]] = {}
    for low, high in groups:
        if not low or low == high or statuses[low] != "matched_no_time":
            continue
        anchor = mainline[low - 1]
        if (statuses[low - 1] != "original" or anchor.length < 8
                or stamp_evidence(anchor.time, anchor.separator) == "separator_conflict"):
            continue
        bridge = context_bridge(anchor, mainline[low], hits[low:min(low + 2, high)], secondary)
        if not bridge:
            continue
        for index in range(low, high):
            if (statuses[index] != "matched_no_time" or mainline[index].separator
                    or any(hit["separator"] or hit["context_conflict"] for hit in hits[index])):
                break
            statuses[index], proposals[index] = "inherited_context", anchor.time
            sources[index] = {"message_no": low, "bridge_file_id": bridge}
    return sources


class ChatJsonMerger:
    """聊天消息 JSON 还原工具：长图定主线，截图补时间。"""

    def merge(
        self,
        primary_records: list[dict[str, Any]],
        frame_records: list[dict[str, Any]],
        debug_flag: bool = False,
    ) -> dict[str, Any]:
        """F01：统一聊天记录还原入口。"""
        self._reset()
        primary = self._normalize_records(deepcopy(primary_records), debug_flag)
        frames = self._normalize_records(deepcopy(frame_records), debug_flag)
        if debug_flag:
            logger.info("[MERGE_JSON][INIT] primary={} frame={}", len(primary), len(frames))
        self._stats["frame_message_count"] = sum(len(record["messages"]) for record in frames)
        if not primary:
            return self._build_result([], frames, debug_flag)

        self._confirmed_pairs = self._collect_confirmed_pairs(frames)
        primary_messages = self._build_primary_sequence(primary, debug_flag)
        self._stats["primary_message_count"] = len(primary_messages)

        messages = primary_messages
        pending = []
        for record_id, record in enumerate(frames):
            messages, remaining = self._merge_frame(messages, record, record_id, debug_flag)
            if remaining:
                pending.append(remaining)
        retry = self._retry_unmatched_records(messages, pending, debug_flag)
        return self._build_result(retry["messages"], retry["unmatched_records"], debug_flag)

    def _merge_frame(self, messages: list[dict[str, Any]], record: dict[str, Any],
                     record_id: int, debug_flag: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        self._frame_record_id = record_id
        local = record["messages"]
        result = self._match_sequence(messages, local, debug_flag)
        result.update(record_id=record_id, frame_messages=local)
        plan = {"frames": [result]}
        messages = self._merge_matched_messages(messages, local, plan, debug_flag)
        messages = self._complete_timestamps(messages, local, plan, debug_flag)
        before_count = len(messages)
        messages = self._insert_missing_messages(messages, local, plan, debug_flag)
        handled = {p["frame_index"] for p in result["matched_pairs"] if not p.get("ambiguous")}
        handled.update(i for m in messages for ref in m.get("sources", [])
                       if ref.get("file_id") == f"B/{record_id}"
                       for i in [ref.get("frame_index")] if isinstance(i, int))
        remaining = sorted(set(range(len(local))) - handled)
        if debug_flag:
            logger.info("[MERGE_JSON][INCREMENT] record={} inserted={} remaining={}", record_id, len(messages)-before_count, remaining)
        return messages, ({**record, "record_id": record_id, "unmatched_indices": remaining, "unmatched_reasons": {i: "ambiguous_alignment" if i in result["ambiguous_indices"] else "unconfirmed_alignment" for i in remaining}} if remaining else None)

    @staticmethod
    def load_json(json_dir: str | Path, debug_flag: bool = False) -> list[dict[str, Any]]:
        """F02：读取目录中的 OCR JSON，按文件名数字顺序排列。"""
        root = Path(json_dir)
        if not root.is_dir():
            raise NotADirectoryError(f"JSON 目录不存在: {root}")

        def natural(path: Path) -> list:
            return [int(part) if part.isdecimal() else part.casefold()
                    for part in re.split(r"(\d+)", path.name)]

        records: list[dict[str, Any]] = []
        for path in sorted((item for item in root.iterdir()
                            if item.is_file() and item.suffix.lower() == ".json"), key=natural):
            try:
                record = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"{path} 读取失败: {exc}") from exc
            if not (isinstance(record, dict) and isinstance(record.get("source"), dict)
                    and isinstance(record.get("messages"), list)):
                raise ValueError(f"{path} 不是有效的 OCR 结果，需要 source 与 messages")
            records.append(record)
        if debug_flag:
            logger.info("[MERGE_JSON][LOAD] dir={} count={}", root, len(records))
        return records

    @staticmethod
    def save_json(
        records: list[dict[str, Any]],
        json_dir: str | Path,
        prefix: str,
        debug_flag: bool = False,
    ) -> None:
        """F03：逐条保存 JSON 记录，仅用于 Debug 与独立测试。"""
        if not prefix or Path(prefix).name != prefix or "/" in prefix or "\\" in prefix:
            raise ValueError("Invalid JSON prefix")
        root = Path(json_dir)
        root.mkdir(parents=True, exist_ok=True)
        for index, record in enumerate(records, 1):
            path = root / f"{prefix}{index}.json"
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path in root.iterdir():
            match = re.fullmatch(re.escape(prefix) + r"(\d+)\.json", path.name)
            if match and path.is_file() and int(match[1]) > len(records):
                path.unlink()
        if debug_flag:
            logger.info("[MERGE_JSON][SAVE] dir={} prefix={} count={}", root, prefix, len(records))

    def _reset(self) -> None:
        self._rows: list[Row] = []
        self._groups: list[tuple[int, int]] = []
        self._secondary: dict[str, list[Row]] = {}
        self._confirmed_pairs: set = set()
        self._frame_record_id = 0
        self._reversals: list[list[int]] = []
        self._stats: dict[str, int] = defaultdict(int)

    def _normalize_records(
        self,
        records: list[dict[str, Any]],
        debug_flag: bool = False,
    ) -> list[dict[str, Any]]:
        """F04：统一 OCR 数据结构，不改写原始内容。"""
        normalized = []
        for index, record in enumerate(records or []):
            if not isinstance(record, dict):
                continue
            source = record.get("source") if isinstance(record.get("source"), dict) else {}
            if not source.get("file_name"):
                source = {**source, "file_name": f"record_{index + 1}"}
            messages = []
            for message in record.get("messages") or []:
                if not isinstance(message, dict):
                    continue
                body = str(message.get("content") or message.get("text") or "")
                sender = str(message.get("sender") or message.get("speaker_role") or "")
                messages.append({**message, "sender": sender, "content": body})
            separators = [item for item in record.get("time_separators") or [] if isinstance(item, dict)]
            normalized.append({"source": source, "messages": messages, "time_separators": separators})
        if debug_flag:
            logger.info("[MERGE_JSON][NORMALIZE] records={} messages={}",
                        len(normalized), sum(len(record["messages"]) for record in normalized))
        return normalized

    @staticmethod
    def _normalize_content(content: str) -> str:
        """F05：标准化匹配文本，不修改原始内容。

        NFKC 统一全角与半角，去掉空白、不可见字符和普通标点；
        数字、小数点、货币符号等有实际含义的字符保留。
        """
        text = unicodedata.normalize("NFKC", str(content or ""))
        text = text.replace("−", "-")
        text = "".join(char for char in text if not char.isspace() and unicodedata.category(char) not in {"Cf", "Cc"})
        chars = []
        for index, char in enumerate(text):
            category = unicodedata.category(char)
            if char.isspace() or category in {"Cf", "Cc"}:
                continue
            # 数字相邻的标点可能表示金额、日期、时刻或比例。
            before = text[index - 1] if index else ""
            after = text[index + 1:index + 2]
            numeric_punctuation = char in ".,/:" and before.isdecimal() and after.isdecimal()
            if category.startswith("P") and char not in "-%‰‱+" and not numeric_punctuation:
                continue
            chars.append(char)
        return "".join(chars).casefold()

    @staticmethod
    def _message_side(message: dict[str, Any]) -> str:
        """返回消息左右方向，优先使用显式字段，其次按发送人推断。"""
        side = clean(message.get("side")).lower()
        if side in {"left", "right"}:
            return side
        if side and side not in MISSING:
            return ""
        role = clean(message.get("speaker_role")).lower()
        if role in {"self", "other"}:
            return "right" if role == "self" else "left"
        sender = clean(message.get("sender"))
        if sender in {"我", "自己"} or sender.lower() in {"me", "self"}:
            return "right"
        return "left"

    @staticmethod
    def _digit_signature(text: str) -> tuple[str, ...]:
        """从原文提取关键数字和符号，避免标准化掩盖冲突。"""
        text = unicodedata.normalize("NFKC", str(text or "")).replace("−", "-")
        text = "".join(char for char in text if unicodedata.category(char) not in {"Cf", "Cc"})
        # 保留数字分组、日期单位、正负号、百分比和货币标记。
        # 货币符号及数字相关单位独立比较；普通文字不参与签名。
        pattern = r"\d+(?:\s*[.,/:]\s*\d+)*|[-+%‰‱]|(?<=\d)\s*[年月日元角分块万亿]"
        tokens = []
        currency_chars = "".join(sorted({char for char in text if unicodedata.category(char) == "Sc"}))
        if currency_chars:
            pattern += "|[" + re.escape(currency_chars) + "]"
        for match in re.finditer(pattern, text):
            tokens.append(re.sub(r"\s+", "", match.group()))
        return tuple(tokens)

    @staticmethod
    def _levenshtein(left: str, right: str) -> int:
        """计算两条文本的编辑距离。"""
        if left == right:
            return 0
        if not left or not right:
            return max(len(left), len(right))
        previous = list(range(len(right) + 1))
        for i, left_char in enumerate(left, 1):
            current = [i]
            for j, right_char in enumerate(right, 1):
                current.append(min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left_char != right_char),
                ))
            previous = current
        return previous[-1]

    def _content_match(self, primary_body: str, frame_body: str) -> tuple[str, float]:
        """把内容匹配分为精确、标准化、模糊三级。"""
        if not primary_body.strip() or not frame_body.strip():
            return "none", 0.0
        if primary_body == frame_body:
            return "exact", 1.0
        if self._digit_signature(primary_body) != self._digit_signature(frame_body):
            return "none", 0.0
        left = self._normalize_content(primary_body)
        right = self._normalize_content(frame_body)
        if not left or not right:
            return "none", 0.0
        if left == right:
            return "normalized", 1.0
        length = max(len(left), len(right))
        if min(len(left), len(right)) <= _SHORT_TEXT_MAX:
            return "none", 0.0
        distance = self._levenshtein(left, right)
        similarity = 1.0 - distance / length
        if length <= _EDIT_DISTANCE_LENGTH_MAX:
            return ("fuzzy", similarity) if distance <= 1 else ("none", similarity)
        return ("fuzzy", similarity) if similarity >= _FUZZY_MIN_SIMILARITY else ("none", similarity)

    def _identity_key(self, message: dict[str, Any]) -> tuple[str, str] | None:
        """生成用于重复检测的稳定身份键。"""
        sender = clean(message.get("sender"))
        if not sender or sender.lower() in WEAK_SENDER:
            return None
        content = self._normalize_content(message.get("content"))
        if not content:
            return None
        return sender.casefold(), content

    @staticmethod
    def _timestamp_conflict(primary_message: dict[str, Any], frame_message: dict[str, Any]) -> bool:
        """两侧都有完整时间且不一致时视为时间冲突。"""
        left = clock(primary_message.get("timestamp"))
        right = clock(frame_message.get("timestamp"))
        return bool(left and right and left != right)

    def _valid_insert_block(
        self,
        frame_messages: list[dict[str, Any]],
        indices: list[int],
        existing_keys: set[tuple[str, str]],
    ) -> bool:
        """校验一段截图消息能否整体进入插入方案。"""
        if not indices:
            return False
        for index in indices:
            message = frame_messages[index]
            if not clean(message.get("content")) or clean(message.get("sender")).lower() in WEAK_SENDER:
                return False
            if self._looks_like_time_text(message.get("content")):
                return False
            if self._identity_key(message) in existing_keys:
                return False
        return True

    @staticmethod
    def _looks_like_time_text(value: Any) -> bool:
        """判断文本是否只是一个时间分隔符。"""
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value or "")))
        return bool(text) and bool(_TIME_TEXT_RE.match(text))

    def _collect_confirmed_pairs(self, frames: list[dict[str, Any]]) -> set:
        """预先构建截图行，并收集相邻两条消息同时可证实的锚点。"""
        pairs: set = set()
        for record_id, record in enumerate(frames):
            file_id = f"B/{record_id}"
            frame_rows = rows(record, file_id)
            self._secondary[file_id] = frame_rows
            counts = Counter(row.key for row in frame_rows)
            for left, right in zip(frame_rows, frame_rows[1:]):
                if (left.key and right.key and counts[left.key] == 1 and left.time and right.time
                        and stamp_evidence(left.time, left.separator) != "separator_conflict"
                        and stamp_evidence(right.time, right.separator) != "separator_conflict"):
                    pairs.add((left.key, left.time, right.key, right.time))
        return pairs

    def _build_primary_sequence(
        self,
        primary_records: list[dict[str, Any]],
        debug_flag: bool = False,
    ) -> list[dict[str, Any]]:
        """F06：按长图顺序建立初始聊天主线。"""
        files = [(f"A/{index + 1}:{record['source']['file_name']}", record)
                 for index, record in enumerate(primary_records)]
        mainline, groups, _ = make_mainline(files, self._confirmed_pairs)
        self._rows, self._groups = mainline, groups
        messages = []
        for row in mainline:
            message = dict(row.raw)
            message.setdefault("source_file", row.refs[0]["file_name"])
            message.setdefault("timestamp", UNKNOWN)
            message["message_no"] = len(messages) + 1
            message["sources"] = list(row.refs)
            message["time_status"] = "original" if row.time else "missing"
            messages.append(message)
        if debug_flag:
            logger.info("[MERGE_JSON][PRIMARY] messages={} groups={}", len(messages), len(groups))
        return messages

    def _match_message(
        self,
        primary_message: dict[str, Any],
        frame_message: dict[str, Any],
        debug_flag: bool = False,
    ) -> dict[str, Any]:
        """F07：单条消息分级匹配，只产生候选匹配关系。"""
        primary_sender = clean(primary_message.get("sender"))
        frame_sender = clean(frame_message.get("sender"))
        primary_body = str(primary_message.get("content") or "")
        frame_body = str(frame_message.get("content") or "")
        primary_kind = clean(primary_message.get("msg_type") or "text").lower()
        frame_kind = clean(frame_message.get("msg_type") or "text").lower()

        sender_matched = (
            bool(primary_sender)
            and primary_sender == frame_sender
            and primary_sender.lower() not in WEAK_SENDER
        )
        primary_side = self._message_side(primary_message)
        frame_side = self._message_side(frame_message)
        side_matched = bool(primary_side and primary_side == frame_side)
        type_matched = primary_kind == frame_kind
        timestamp_conflict = self._timestamp_conflict(primary_message, frame_message)

        match_type, similarity = "none", 0.0
        comparable_text = (primary_kind == frame_kind == "text"
                           and not any(re.fullmatch(r"[\[【].{1,30}[\]】]", body.strip())
                                       for body in (primary_body, frame_body)))
        if sender_matched and side_matched and type_matched and comparable_text:
            match_type, similarity = self._content_match(primary_body, frame_body)

        matched = match_type != "none"
        weight = {
            "exact": _WEIGHT_EXACT,
            "normalized": _WEIGHT_NORMALIZED,
            "fuzzy": similarity,
        }.get(match_type, 0.0)
        result = {
            "matched": matched,
            "match_type": match_type,
            "similarity": round(similarity, 4),
            "weight": round(weight, 4),
            "sender_matched": sender_matched,
            "side_matched": side_matched,
            "type_matched": type_matched,
            "content_matched": matched,
            "timestamp_conflict": timestamp_conflict,
        }
        if debug_flag and matched:
            logger.info(
                "[MERGE_JSON][MATCH] primary_content={} frame_content={} "
                "sender_matched={} match_type={} similarity={:.2f} matched={}",
                primary_body, frame_body, sender_matched, match_type, similarity, matched,
            )
        return result

    def _match_sequence(
        self,
        primary_messages: list[dict[str, Any]],
        frame_messages: list[dict[str, Any]],
        debug_flag: bool = False,
    ) -> dict[str, Any]:
        """F08：Weighted LCS 上下文匹配，只输出匹配关系与插入方案。"""
        file_id = f"B/{getattr(self, '_frame_record_id', 0)}"
        record_id = getattr(self, '_frame_record_id', 0)
        frame_rows = getattr(self, '_secondary', {}).get(file_id) or []
        row_by_index = {row.refs[0]["message_no"] - 1: row for row in frame_rows}
        # Keep original indices for downstream consumers; align in reading order.
        order = list(range(len(frame_messages)))
        if all(y_pos(message) is not None for message in frame_messages):
            order.sort(key=lambda index: y_pos(frame_messages[index]))
        primary_count, frame_count = len(primary_messages), len(order)
        matches = {}
        weights = [[(0, 0)] * frame_count for _ in range(primary_count)]
        for i, primary in enumerate(primary_messages):
            for j, original in enumerate(order):
                frame = frame_messages[original]
                candidate = self._match_message(primary, frame, debug_flag)
                if candidate["matched"]:
                    left, right = clock(primary.get("timestamp")), clock(frame.get("timestamp"))
                    # Time is a tie-breaker, not a hard rejection.
                    time_score = int(bool(left and right and left == right)) - int(candidate["timestamp_conflict"])
                    weights[i][j] = (round(candidate["weight"] * 10000), time_score)
                    matches[i, j] = candidate

        def add(a, b):
            return a[0] + b[0], a[1] + b[1]

        # Prefix and suffix optimum scores identify every edge on an optimal alignment.
        dp = [[(0, 0)] * (frame_count + 1) for _ in range(primary_count + 1)]
        suffix = [[(0, 0)] * (frame_count + 1) for _ in range(primary_count + 1)]
        for i in range(primary_count):
            for j in range(frame_count):
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j], add(dp[i][j], weights[i][j]))
        for i in reversed(range(primary_count)):
            for j in reversed(range(frame_count)):
                suffix[i][j] = max(suffix[i+1][j], suffix[i][j+1], add(suffix[i+1][j+1], weights[i][j]))
        optimum = dp[-1][-1]
        possible = defaultdict(list)
        for i, j in matches:
            if add(add(dp[i][j], weights[i][j]), suffix[i+1][j+1]) == optimum:
                possible[j].append(i)
        # An edge is mandatory iff its frame message cannot be skipped in any optimum
        # and has exactly one possible primary partner.
        mandatory = []
        ambiguous_indices, ambiguous_primary = set(), set()
        candidate_pairs = []
        for j, partners in sorted(possible.items()):
            can_skip = any(add(dp[i][j], suffix[i][j+1]) == optimum for i in range(primary_count+1))
            ambiguous = can_skip or len(partners) != 1
            for i in partners:
                candidate = matches[i,j]
                pair = {"primary_index": i, "frame_index": order[j], "match_type": candidate["match_type"],
                        "similarity": candidate["similarity"], "ambiguous": ambiguous,
                        "_ordered_index": j}
                candidate_pairs.append(pair)
                if ambiguous:
                    ambiguous_indices.add(order[j]); ambiguous_primary.add(i)
                else:
                    mandatory.append(pair)
        reliable = [p for p in mandatory if p["match_type"] in {"exact", "normalized"}]
        strong_single = (len(reliable) == 1 and
                         len(self._normalize_content(primary_messages[reliable[0]["primary_index"]].get("content"))) >= _STRONG_ANCHOR_MIN_LENGTH)
        confirmed = len(reliable) >= 2 or strong_single
        # Fuzzy candidates need reliable anchors on both sides.
        matched_pairs = [p for p in mandatory if confirmed and (p in reliable or
                         (any(q["_ordered_index"] < p["_ordered_index"] for q in reliable) and
                          any(q["_ordered_index"] > p["_ordered_index"] for q in reliable)))]

        runs: list[list[int]] = []
        for position, pair in enumerate(matched_pairs):
            if (position
                    and pair["primary_index"] == matched_pairs[position - 1]["primary_index"] + 1
                    and pair["_ordered_index"] == matched_pairs[position - 1]["_ordered_index"] + 1):
                runs[-1].append(position)
            else:
                runs.append([position])
        for run in runs:
            for position in run:
                matched_pairs[position]["matched_run"] = len(run)

        for pair in matched_pairs:
            frame_position = pair["frame_index"]
            row = row_by_index.get(frame_position)
            moment = row.time if row else clock(frame_messages[frame_position].get("timestamp"))
            separator = row.separator if row else None
            pair["hit"] = {
                "file_id": file_id,
                "file_name": (row.refs[0]["file_name"] if row
                              else frame_messages[frame_position].get("source_file", "")),
                "message_no": (row.refs[0]["message_no"] if row else frame_position + 1),
                "position": (row.raw.get("position") if row
                             else frame_messages[frame_position].get("position")),
                "timestamp": (row.raw.get("timestamp") if row
                              else frame_messages[frame_position].get("timestamp")),
                "time": moment,
                "separator": separator,
                "evidence": stamp_evidence(moment, separator),
                "matched_run": pair["matched_run"],
                "context_conflict": matches[(pair["primary_index"], pair["_ordered_index"])]["timestamp_conflict"],
                "frame_index": frame_position,
                "record_id": record_id,
            }

        insertions = []
        def plan(start, stop, at, kind):
            block = order[start:stop]
            # Never insert a candidate that is unresolved on an optimal alignment.
            if block and not any(j in possible for j in range(start, stop)) and self._valid_insert_block(frame_messages, block, set()):
                insertions.append({"insert_at": at, "frame_indices": block, "insert_type": kind})
        if matched_pairs and len(reliable) >= 2:
            first, last = matched_pairs[0], matched_pairs[-1]
            if first["primary_index"] == 0:
                plan(0, first["_ordered_index"], 0, "prepend")
            for left, right in zip(matched_pairs, matched_pairs[1:]):
                if right["primary_index"] == left["primary_index"] + 1:
                    plan(left["_ordered_index"]+1, right["_ordered_index"], right["primary_index"], "middle")
            if last["primary_index"] == primary_count - 1:
                plan(last["_ordered_index"]+1, frame_count, primary_count, "append")
        paired = {p["frame_index"] for p in matched_pairs}
        planned = {j for item in insertions for j in item["frame_indices"]}
        for pair in candidate_pairs:
            pair.pop("_ordered_index", None)
        if debug_flag:
            logger.info("[MERGE_JSON][SEQUENCE] weight={} time_score={} pairs={} ambiguous={} unmatched={}",
                        optimum[0]/10000, optimum[1], sorted(paired), sorted(ambiguous_indices),
                        sorted(set(order)-paired-planned))
            logger.info("[MERGE_JSON][INSERT_PLAN] {}", insertions)
        return {"matched": bool(matched_pairs), "matched_pairs": matched_pairs,
                "candidate_pairs": candidate_pairs, "insertions": insertions,
                "unmatched_indices": sorted(set(order)-paired-planned),
                "ambiguous_indices": sorted(ambiguous_indices), "ambiguous": sorted(ambiguous_primary),
                "match_weight": optimum[0]/10000}

    def _merge_matched_messages(
        self,
        primary_messages: list[dict[str, Any]],
        frame_messages: list[dict[str, Any]],
        match_result: dict[str, Any],
        debug_flag: bool = False,
    ) -> list[dict[str, Any]]:
        """F09：合并相同消息并记录截图来源。"""
        messages = [{**message, "sources": list(message.get("sources") or []),
                     "frame_hits": list(message.get("frame_hits") or [])} for message in primary_messages]
        matched_primary: set[int] = set()
        for frame in match_result.get("frames") or []:
            for pair in frame.get("matched_pairs") or []:
                if pair.get("ambiguous"):
                    continue
                primary_index = pair["primary_index"]
                if pair["hit"] not in messages[primary_index]["sources"]:
                    messages[primary_index]["sources"].append(pair["hit"])
                if pair["hit"] not in messages[primary_index]["frame_hits"]:
                    messages[primary_index]["frame_hits"].append(pair["hit"])
                matched_primary.add(primary_index)
        self._stats["matched_message_count"] = len(matched_primary)
        if debug_flag:
            logger.info("[MERGE_JSON][MERGE] matched_messages={}", len(matched_primary))
        return messages

    def _complete_timestamps(
        self,
        primary_messages: list[dict[str, Any]],
        frame_messages: list[dict[str, Any]],
        match_result: dict[str, Any],
        debug_flag: bool = False,
    ) -> list[dict[str, Any]]:
        """F10：汇总截图证据，补齐缺失时间且不覆盖原始时间。"""
        hits = [[] for _ in primary_messages]
        for frame in match_result.get("frames") or []:
            for pair in frame.get("matched_pairs") or []:
                if not pair.get("ambiguous"):
                    hit = dict(pair["hit"])
                    hit["time"] = clock(hit.get("timestamp"))
                    hit["evidence"] = stamp_evidence(hit["time"], hit.get("separator"))
                    hits[pair["primary_index"]].append(hit)
        ambiguous = {i for frame in match_result.get("frames") or []
                     for i in frame.get("ambiguous") or []}
        messages = [dict(m) for m in primary_messages]
        completed = 0
        for i, message in enumerate(messages):
            raw = message.get("timestamp")
            original = message.setdefault("original_timestamp", raw)
            evidence = list(message.get("frame_hits", []))
            for hit in hits[i]:
                if hit not in evidence:
                    evidence.append(hit)
            # Recompute from original OCR, not from an earlier provisional fill.
            row = Row({**message, "timestamp": original}, None, 0, clock(original), [], None)
            status, proposal = resolve(row, evidence, i in ambiguous, False)
            message["timestamp"] = proposal if proposal else original
            message["time_status"] = status
            message["time_source"] = "frame" if proposal or (row.time and message.get("inserted")) else ("long_image" if row.time else "none")
            message.pop("time_evidence", None)
            if proposal:
                completed += 1
                message["time_evidence"] = next(h["evidence"] for h in evidence if h["time"] == proposal)
            if debug_flag:
                logger.debug("[MERGE_JSON][TIME] index={} before={} after={} status={}", i, raw, message.get("timestamp"), status)
        reversals = []
        previous = None
        for i, message in enumerate(messages):
            moment = clock(message.get("timestamp"))
            if moment:
                if previous and moment < previous[1]:
                    reversals.append([previous[0] + 1, i + 1])
                    message.setdefault("time_conflicts", [])
                    if "order_conflict" not in message["time_conflicts"]:
                        message["time_conflicts"].append("order_conflict")
                    if message.get("time_status") not in CONFLICT_STATUSES:
                        message["time_status"] = "order_conflict"
                previous = (i, moment)
        self._stats["timestamp_completed_count"] = completed
        self._reversals = reversals
        return messages

    def _insert_missing_messages(
        self,
        primary_messages: list[dict[str, Any]],
        frame_messages: list[dict[str, Any]],
        match_result: dict[str, Any],
        debug_flag: bool = False,
    ) -> list[dict[str, Any]]:
        """F11：按 F08 的插入方案把缺失消息放回主线。"""
        insertions = defaultdict(list)
        inserted = 0
        for frame in match_result.get("frames") or []:
            local = frame.get("frame_messages") or []
            for plan in frame.get("insertions") or []:
                index = plan["insert_at"]
                block = [local[i] for i in plan["frame_indices"]]
                prepared = self._prepare_insert_block(block, set())
                if prepared is not None:
                    for item, frame_index in zip(prepared, plan["frame_indices"]):
                        item["sources"].append({"file_id": f"B/{frame.get('record_id', 0)}", "frame_index": frame_index, "timestamp": item.get("timestamp"), "position": item.get("position"), "file_name": local[frame_index].get("source_file", "")})
                    insertions[index].append(prepared)
        # Multiple observations of the same gap: merge only identical ordered blocks.
        # Distinct blocks require additional alignment in V07.04.
        for index, blocks in list(insertions.items()):
            first = blocks[0]
            signature = lambda block: [(m.get("sender"), m.get("side"), m.get("msg_type"), m.get("content")) for m in block]
            if any(signature(block) != signature(first) for block in blocks[1:]):
                if debug_flag:
                    logger.warning("[MERGE_JSON][INSERT] unresolved gap={} blocks={}", index, len(blocks))
                del insertions[index]
                continue
            for block in blocks[1:]:
                for old, new in zip(first, block):
                    old["sources"].extend(new["sources"])
                    if clean(old.get("timestamp")).lower() in MISSING:
                        old["timestamp"] = new.get("timestamp")
                    elif clock(new.get("timestamp")) and clock(old.get("timestamp")) != clock(new.get("timestamp")):
                        old["time_status"] = "time_conflict"
            insertions[index] = [first]

        if not insertions:
            self._stats["inserted_message_count"] = 0
            return [dict(message) for message in primary_messages]

        messages: list[dict[str, Any]] = []
        for index, message in enumerate(primary_messages):
            # insert_at = index 表示插在该条主线消息之前。
            for block in insertions.get(index, []):
                for item in block:
                    self._apply_insert_time(item, primary_messages, index - 1, index)
                    messages.append(item)
                    inserted += 1
            messages.append(message)
        for block in insertions.get(len(primary_messages), []):
            for item in block:
                self._apply_insert_time(item, primary_messages, len(primary_messages) - 1,
                                        len(primary_messages))
                messages.append(item)
                inserted += 1
        for number, message in enumerate(messages, 1):
            message["message_no"] = number
        self._stats["inserted_message_count"] = inserted
        if debug_flag:
            logger.info("[MERGE_JSON][INSERT] inserted={}", inserted)
        return messages

    @staticmethod
    def _apply_insert_time(
        item: dict[str, Any],
        primary_messages: list[dict[str, Any]],
        low_index: int,
        high_index: int,
    ) -> None:
        """只有落在相邻两条主线消息时间之间时才保留插入消息的时间。"""
        low_time = clock(primary_messages[low_index].get("timestamp")) \
            if 0 <= low_index < len(primary_messages) else None
        high_time = clock(primary_messages[high_index].get("timestamp")) \
            if 0 <= high_index < len(primary_messages) else None
        moment = clock(item.get("timestamp"))
        item.setdefault("time_status", "inserted")
        item["time_source"] = "frame" if moment else "none"
        if moment and ((low_time and moment < low_time) or (high_time and moment > high_time)):
            item["time_status"] = "order_conflict"

    def _prepare_insert_block(
        self,
        block: list[dict[str, Any]],
        existing: set[tuple[str, str]],
    ) -> list[dict[str, Any]] | None:
        """校验一段尚未匹配的消息能否作为整体插入主线。"""
        if not block:
            return None
        prepared = []
        for message in block:
            if not clean(message.get("content")) or clean(message.get("sender")).lower() in WEAK_SENDER:
                return None
            if message.get("msg_type") == "time_separator":
                return None
            item = dict(message)
            item.setdefault("timestamp", UNKNOWN)
            item["time_status"] = "inserted"
            item["inserted"] = True
            item["sources"] = list(message.get("sources") or []) + [dict(message)]
            prepared.append(item)
        return prepared

    def _retry_unmatched_records(
        self,
        primary_messages: list[dict[str, Any]],
        unmatched_records: list[dict[str, Any]],
        debug_flag: bool = False,
    ) -> dict[str, Any]:
        """F12：基于更新后的主线再次检查未匹配记录。"""
        still_unmatched = []
        messages = primary_messages
        for record in unmatched_records:
            messages, remaining = self._merge_frame(messages, record, record["record_id"], debug_flag)
            if remaining:
                still_unmatched.append(remaining)
        recovered = len(unmatched_records) - len(still_unmatched)
        if debug_flag:
            logger.info("[MERGE_JSON][RETRY] recovered={} remaining={}", recovered, len(still_unmatched))
        return {"messages": messages, "recovered_count": recovered, "unmatched_records": still_unmatched}

    def _build_result(
        self,
        messages: list[dict[str, Any]],
        unmatched_records: list[dict[str, Any]],
        debug_flag: bool = False,
    ) -> dict[str, Any]:
        """F13：构建最终聊天记录 JSON。"""
        self._stats["matched_message_count"] = sum(bool(m.get("frame_hits")) for m in messages)
        self._stats["inserted_message_count"] = sum(bool(m.get("inserted")) for m in messages)
        self._stats["timestamp_completed_count"] = sum(m.get("time_source") == "frame" and not m.get("inserted") and bool(clock(m.get("timestamp"))) for m in messages)
        self._reversals = []
        previous = None
        for number, message in enumerate(messages, 1):
            message["message_no"] = number
            moment = clock(message.get("timestamp"))
            if moment:
                if previous and moment < previous[1]:
                    self._reversals.append([previous[0], number])
                    message.setdefault("time_conflicts", [])
                    if "order_conflict" not in message["time_conflicts"]:
                        message["time_conflicts"].append("order_conflict")
                    if message.get("time_status") not in CONFLICT_STATUSES:
                        message["time_status"] = "order_conflict"
                previous = (number, moment)
        conflicts = []
        for message in messages:
            status = message.get("time_status")
            if status not in CONFLICT_STATUSES:
                continue
            conflicts.append({
                "message_no": message.get("message_no"),
                "sender": message.get("sender"),
                "content": message.get("content"),
                "status": status,
                "timestamp": message.get("timestamp"),
                "candidates": sorted({hit["time"] for hit in message.get("frame_hits") or []
                                      if hit.get("time")}),
            })
        status_counts = dict(Counter(message.get("time_status") for message in messages))
        summary = {
            "primary_message_count": self._stats["primary_message_count"],
            "frame_message_count": self._stats["frame_message_count"],
            "matched_message_count": self._stats["matched_message_count"],
            "timestamp_completed_count": self._stats["timestamp_completed_count"],
            "inserted_message_count": self._stats["inserted_message_count"],
            "final_message_count": len(messages),
            "unmatched_record_count": len(unmatched_records),
            "status_counts": status_counts,
            "order_reversals": getattr(self, "_reversals", []),
        }
        if debug_flag:
            logger.info("[MERGE_JSON][RESULT] {}", summary)
        for message in messages:
            message.pop("frame_hits", None)
        return {
            "summary": summary,
            "messages": messages,
            "conflicts": conflicts,
            "unmatched_records": [
                {"source": record.get("source"),
                 "message_count": len(record.get("unmatched_indices", record.get("messages") or [])),
                 "messages": [record["messages"][i] for i in record.get("unmatched_indices", range(len(record.get("messages") or [])))],
                 "unmatched_indices": list(record.get("unmatched_indices", range(len(record.get("messages") or [])))),
                 "reason": "unconfirmed_alignment",
                 "reasons": record.get("unmatched_reasons", {})}
                for record in unmatched_records
            ],
        }


def reconcile_chat_messages(
    primary_records: list[dict[str, Any]],
    secondary_records: list[dict[str, Any]],
    debug_flag: bool = False,
) -> dict[str, Any]:
    """兼容既有业务调用：返回含 messages 的还原结果。"""
    return ChatJsonMerger().merge(primary_records, secondary_records, debug_flag=debug_flag)
