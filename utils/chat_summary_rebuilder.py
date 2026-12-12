"""Rebuild chat messages from adjacent image OCR results."""

from __future__ import annotations

import re
import string
from typing import Any

from utils.chat_message_fusion import resolve_message_timestamp


_WHITESPACE_RE = re.compile(r"\s+")
_UNKNOWN_TIMES = {"none", "null", "unknown"}
_UNKNOWN_TIME_LABEL = "未找到上下文时间"
_MIN_FUZZY_TEXT_LENGTH = 10
_MIN_FUZZY_SIMILARITY = 0.88
_SENDER_SENTENCE_PUNCTUATION = set("，。！？；：、,.!?;:")


def _normalize_message_text(value: Any) -> str:
    """Normalize whitespace and punctuation for comparison, not for output."""
    compact = _WHITESPACE_RE.sub("", str(value or "")).casefold()
    return "".join(char for char in compact if char not in string.punctuation and char not in _SENDER_SENTENCE_PUNCTUATION)


def _is_sender_identity(value: Any) -> bool:
    """Reject sentence-like OCR fragments from sender identity comparisons."""
    sender = str(value or "").strip()
    if not sender:
        return False
    if sender.casefold() in {"unknown", "未识别", "未知", "none", "null"}:
        return False
    if len(sender) > 12 or any(char in sender for char in _SENDER_SENTENCE_PUNCTUATION):
        return False
    return True


def _message_text_variants(message: dict[str, Any]) -> set[str]:
    """Include sender text only when OCR likely split message text into sender."""
    sender = _normalize_message_text(message.get("sender"))
    content = _normalize_message_text(message.get("content"))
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


def _variant_similarity(left: set[str], right: set[str], threshold: float) -> int | None:
    if left & right:
        return 1000
    scores = [
        score for left_text in left for right_text in right
        if (score := _fuzzy_similarity(left_text, right_text, threshold)) is not None
    ]
    return max(scores, default=None)


def _valid_send_time(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or "未找到" in cleaned or cleaned.casefold() in _UNKNOWN_TIMES:
        return None
    return cleaned


def _edit_distance(left: str, right: str) -> int:
    """Return the Levenshtein distance using memory proportional to the shorter text."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def _fuzzy_similarity(left: str, right: str, threshold: float) -> int | None:
    """Return a scaled similarity for a small OCR variation, or None if too different."""
    if min(len(left), len(right)) < _MIN_FUZZY_TEXT_LENGTH or left == right:
        return None
    longest = max(len(left), len(right))
    distance = _edit_distance(left, right)
    # A small fixed edit budget keeps long messages from accepting broad rewrites.
    if distance > max(1, min(3, int(longest * 0.08))):
        return None
    similarity = 1.0 - distance / longest
    if similarity < max(_MIN_FUZZY_SIMILARITY, threshold):
        return None
    return round(similarity * 1000)


def _prepare_image_messages(image_results: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Copy OCR messages and snapshot their original time and source position."""
    images: list[list[dict[str, Any]]] = []
    next_message_id = 0
    for image_index, result in enumerate(image_results):
        source = result.get("source") if isinstance(result.get("source"), dict) else {}
        prepared: list[dict[str, Any]] = []
        raw_messages = result.get("messages") or []
        for source_index, raw_message in enumerate(raw_messages):
            if not isinstance(raw_message, dict):
                continue
            content = raw_message.get("content") or raw_message.get("text", "")
            if not str(content or "").strip():
                continue
            raw_timestamp = raw_message.get("timestamp")
            raw_send_time = raw_message.get("send_time")
            raw_confidence = raw_message.get("confidence", raw_message.get("ocr_confidence"))
            try:
                ocr_confidence = float(raw_confidence) if raw_confidence is not None else 0.0
            except (TypeError, ValueError):
                ocr_confidence = 0.0
            raw_time = (
                raw_timestamp if _valid_send_time(raw_timestamp)
                else raw_send_time if _valid_send_time(raw_send_time)
                else raw_timestamp or raw_send_time or ""
            )
            original_time = _valid_send_time(raw_time)
            source_file = raw_message.get("source_file") or source.get("file_name", "")
            frame_index = raw_message.get("frame_index", source.get("frame_index"))
            timestamp_seconds = raw_message.get(
                "timestamp_seconds", source.get("timestamp_seconds")
            )
            sequence_role = raw_message.get("sequence_role", source.get("sequence_role"))
            direction = raw_message.get("direction", source.get("direction"))
            ocr_source_file = raw_message.get("ocr_source_file", source.get("file_name", ""))
            timestamp_start = raw_message.get(
                "timestamp_start_seconds", source.get("timestamp_start_seconds")
            )
            timestamp_end = raw_message.get(
                "timestamp_end_seconds", source.get("timestamp_end_seconds")
            )
            source_record = {
                "source_image_index": image_index,
                "source_index": source_index,
                "source_file": source_file,
                "ocr_source_file": ocr_source_file,
                "frame_index": frame_index,
                "timestamp_seconds": timestamp_seconds,
                "sequence_role": sequence_role,
                "direction": direction,
                "timestamp_start_seconds": timestamp_start,
                "timestamp_end_seconds": timestamp_end,
                "position": raw_message.get("position"),
                "original_timestamp": raw_time,
            }
            prepared.append({
                "sender": str(raw_message.get("sender") or "").strip(),
                "timestamp": raw_time,
                "time_source": raw_message.get("time_source") or (
                    "explicit" if original_time else "unknown"
                ),
                "time_status": raw_message.get("time_status") or (
                    "RECOGNIZED" if original_time else "UNKNOWN"
                ),
                "conflicting_timestamps": raw_message.get("conflicting_timestamps", []),
                "content": str(content).strip(),
                "msg_type": str(raw_message.get("msg_type") or "text").strip(),
                "position": raw_message.get("position"),
                "source_file": source_file,
                "ocr_source_file": ocr_source_file,
                "frame_index": frame_index,
                "timestamp_seconds": timestamp_seconds,
                "sequence_role": sequence_role,
                "direction": direction,
                "timestamp_start_seconds": timestamp_start,
                "timestamp_end_seconds": timestamp_end,
                "_original_send_time": original_time,
                "_send_time": original_time,
                "_source_image": image_index,
                "_source_index": source_index,
                "_message_id": next_message_id,
                "_ocr_confidence": ocr_confidence,
                "_sources": [source_record],
            })
            next_message_id += 1
        images.append(prepared)
    return images


def _adjacent_match_edges(
    left: list[dict[str, Any]], right: list[dict[str, Any]],
    similarity_threshold: float = 0.88,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return unambiguous exact or small-variation matches in every best alignment."""
    left_count, right_count = len(left), len(right)
    scores: list[list[tuple[int, int, int, int, int]]] = [
        [((0, 0, 0, 0, 0)) for _ in range(right_count + 1)] for _ in range(left_count + 1)
    ]
    # Each bit represents an edge common to all optimal alignments for that cell.
    required_edges = [[0 for _ in range(right_count + 1)] for _ in range(left_count + 1)]

    left_texts = [_message_text_variants(message) for message in left]
    right_texts = [_message_text_variants(message) for message in right]
    exact_left = {
        i for i, _message in enumerate(left)
        if left_texts[i] and any(
            left_texts[i] & right_texts[j]
            and _message.get("msg_type") == right[j].get("msg_type")
            for j in range(right_count)
        )
    }
    exact_right = {
        j for j, _message in enumerate(right)
        if right_texts[j] and any(
            right_texts[j] & left_texts[i]
            and _message.get("msg_type") == left[i].get("msg_type")
            for i in range(left_count)
        )
    }

    # Fuzzy matching is permitted only for a mutually unique best candidate.
    # Unknown senders are excluded because they provide no useful identity evidence.
    fuzzy_candidates: dict[tuple[int, int], int] = {}
    left_options: dict[int, list[tuple[int, int]]] = {}
    right_options: dict[int, list[tuple[int, int]]] = {}
    for i, left_message in enumerate(left):
        if i in exact_left:
            continue
        for j, right_message in enumerate(right):
            if j in exact_right:
                continue
            if (left_message.get("msg_type") != right_message.get("msg_type")
                    or not _senders_compatible(left_message, right_message)):
                continue
            left_time = left_message.get("_original_send_time")
            right_time = right_message.get("_original_send_time")
            similarity = _variant_similarity(left_texts[i], right_texts[j], similarity_threshold)
            if similarity is None:
                continue
            fuzzy_candidates[(i, j)] = similarity
            left_options.setdefault(i, []).append((similarity, j))
            right_options.setdefault(j, []).append((similarity, i))

    def unique_best(options: list[tuple[int, int]]) -> int | None:
        ranked = sorted(options, reverse=True)
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 40:
            return None
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            return None
        return ranked[0][1]

    fuzzy_edges = {
        (i, j): similarity
        for (i, j), similarity in fuzzy_candidates.items()
        if unique_best(left_options[i]) == j and unique_best(right_options[j]) == i
    }

    for i in range(1, left_count + 1):
        for j in range(1, right_count + 1):
            options = [
                (scores[i - 1][j], required_edges[i - 1][j]),
                (scores[i][j - 1], required_edges[i][j - 1]),
            ]
            left_msg, right_msg = left[i - 1], right[j - 1]
            left_text, right_text = left_texts[i - 1], right_texts[j - 1]
            same_type = left_msg.get("msg_type") == right_msg.get("msg_type")
            left_sender = str(left_msg.get("sender") or "").strip()
            right_sender = str(right_msg.get("sender") or "").strip()
            sender_confirms = left_sender == right_sender and _is_sender_identity(left_sender)
            left_send_time = left_msg.get("_original_send_time")
            right_send_time = right_msg.get("_original_send_time")
            time_confirms = not (
                left_send_time and right_send_time and left_send_time != right_send_time
            )
            exact_match = bool(
                left_text & right_text and same_type
                and _senders_compatible(left_msg, right_msg)
            )
            fuzzy_score = fuzzy_edges.get((i - 1, j - 1))
            if exact_match or (fuzzy_score is not None and same_type):
                prior = scores[i - 1][j - 1]
                match_score = (
                    prior[0] + 1,
                    prior[1] + int(exact_match),
                    prior[2] + int(left_msg.get("sender") == right_msg.get("sender")),
                    prior[3] + (1000 if exact_match else fuzzy_score or 0),
                    prior[4] + int(time_confirms),
                )
                edge_bit = 1 << ((i - 1) * right_count + (j - 1))
                options.append((match_score, required_edges[i - 1][j - 1] | edge_bit))

            best_score = max(score for score, _ in options)
            optimal_masks = [mask for score, mask in options if score == best_score]
            common_mask = optimal_masks[0]
            for mask in optimal_masks[1:]:
                common_mask &= mask
            scores[i][j] = best_score
            required_edges[i][j] = common_mask

    mask = required_edges[left_count][right_count]
    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    while mask:
        lowest_bit = mask & -mask
        bit_index = lowest_bit.bit_length() - 1
        left_index, right_index = divmod(bit_index, right_count)
        matches.append((left[left_index], right[right_index]))
        mask ^= lowest_bit
    matches.sort(key=lambda pair: (pair[0]["_source_index"], pair[1]["_source_index"]))
    return matches


def _match_adjacent_images(
    images: list[list[dict[str, Any]]],
    similarity_threshold: float = 0.88,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for index in range(len(images) - 1):
        matches.extend(_adjacent_match_edges(
            images[index], images[index + 1], similarity_threshold,
        ))
    return matches


def _deduplicate_adjacent_messages(
    images: list[list[dict[str, Any]]],
    matches: list[tuple[dict[str, Any], dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Collapse confirmed match chains while retaining every original source."""
    messages = [message for image in images for message in image]
    parent = {message["_message_id"]: message["_message_id"] for message in messages}
    component_images = {
        message["_message_id"]: {message["_source_image"]} for message in messages
    }

    def find(message_id: int) -> int:
        while parent[message_id] != message_id:
            parent[message_id] = parent[parent[message_id]]
            message_id = parent[message_id]
        return message_id

    for left, right in matches:
        left_root, right_root = find(left["_message_id"]), find(right["_message_id"])
        if left_root == right_root:
            continue
        # A transitive chain must never merge two separate messages from one image.
        if component_images[left_root] & component_images[right_root]:
            continue
        parent[right_root] = left_root
        component_images[left_root].update(component_images[right_root])

    groups: dict[int, list[dict[str, Any]]] = {}
    for message in messages:
        groups.setdefault(find(message["_message_id"]), []).append(message)

    canonical: list[dict[str, Any]] = []
    for group in groups.values():
        group.sort(key=lambda item: (item["_source_image"], item["_source_index"]))
        primary = dict(group[0])
        content_variants: dict[str, dict[str, Any]] = {}
        for item in group:
            content_candidates = [str(item.get("content") or "").strip()]
            sender = str(item.get("sender") or "").strip()
            if content_candidates[0] and sender and not _is_sender_identity(sender):
                content_candidates.append(f"{sender}{content_candidates[0]}")
            for content in content_candidates:
                normalized = _normalize_message_text(content)
                if not normalized:
                    continue
                variant = content_variants.setdefault(normalized, {
                    "content": content,
                    "count": 0,
                    "confidence": 0.0,
                    "first_seen": (item["_source_image"], item["_source_index"]),
                })
                variant["count"] += 1
                try:
                    variant["confidence"] += float(item.get("_ocr_confidence") or 0.0)
                except (TypeError, ValueError):
                    pass
        if content_variants:
            selected_variant = max(
                content_variants.values(),
                key=lambda item: (
                    item["count"], item["confidence"], len(item["content"]),
                    tuple(-value for value in item["first_seen"]),
                ),
            )
            primary["content"] = selected_variant["content"]

        sender_counts: dict[str, int] = {}
        for item in group:
            sender = str(item.get("sender") or "").strip()
            if _is_sender_identity(sender):
                sender_counts[sender] = sender_counts.get(sender, 0) + 1
        if sender_counts:
            primary["sender"] = max(
                sender_counts,
                key=lambda sender: (
                    sender_counts[sender],
                    next((float(item.get("_ocr_confidence") or 0.0) for item in group
                          if item.get("sender") == sender), 0.0),
                    sender,
                ),
            )

        time_result = resolve_message_timestamp([
            {
                "timestamp": item.get("_original_send_time"),
                "time_source": item.get("time_source") or (
                    "explicit" if item.get("_original_send_time") else "unknown"
                ),
                "time_status": item.get("time_status") or (
                    "RECOGNIZED" if item.get("_original_send_time") else "UNKNOWN"
                ),
                "conflicting_timestamps": item.get("conflicting_timestamps", []),
            }
            for item in group
        ])
        primary["_send_time"] = time_result["timestamp"]
        primary["_timestamp_status"] = time_result["time_status"]
        primary["timestamp"] = time_result["timestamp"] or _UNKNOWN_TIME_LABEL
        primary["time_source"] = time_result["time_source"]
        primary["conflicting_timestamps"] = time_result["conflicting_timestamps"]

        all_sources = [source for item in group for source in item["_sources"]]
        all_sources.sort(key=lambda item: (
            item["source_image_index"], item["source_index"],
        ))
        primary["_sources"] = all_sources
        primary["_member_message_ids"] = [item["_message_id"] for item in group]
        primary["_canonical_id"] = len(canonical)
        canonical.append(primary)
    return canonical


def _source_key(message: dict[str, Any]) -> tuple[int, int]:
    return message["_source_image"], message["_source_index"]


def _rebuild_message_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve sequence order established by source images and message positions."""
    if not messages:
        return []
    ordered = sorted(messages, key=_source_key)
    result: list[dict[str, Any]] = []
    for sequence_index, message in enumerate(ordered):
        public_message = {
            "sequence_index": sequence_index,
            "sender": message["sender"],
            "timestamp": message.get("timestamp") or _UNKNOWN_TIME_LABEL,
            "time_status": message.get("_timestamp_status", "UNKNOWN"),
            "content": message["content"],
            "msg_type": message["msg_type"],
            "position": message.get("position"),
            "source_file": message.get("source_file", ""),
            "ocr_source_file": message.get("ocr_source_file", ""),
            "frame_index": message.get("frame_index"),
            "timestamp_seconds": message.get("timestamp_seconds"),
            "sequence_role": message.get("sequence_role"),
            "direction": message.get("direction"),
            "sources": message.get("_sources", []),
        }
        if message.get("conflicting_timestamps"):
            public_message["conflicting_timestamps"] = message["conflicting_timestamps"]
        result.append(public_message)
    return result


def rebuild_chat_messages(
    image_results: list[dict[str, Any]],
    secondary_image_results: list[dict[str, Any]] | None = None,
    similarity_threshold: float = 0.88,
) -> list[dict[str, Any]]:
    """Rebuild a conversation, preserving primary observations over supplements."""
    secondary_image_results = secondary_image_results or []
    primary_count = len(image_results)
    images = _prepare_image_messages([*image_results, *secondary_image_results])
    matches = _match_adjacent_images(images[:primary_count], similarity_threshold)
    matches.extend(_match_adjacent_images(images[primary_count:], similarity_threshold))
    for primary_image in images[:primary_count]:
        for secondary_image in images[primary_count:]:
            primary_time_bounds = next((
                (message.get("timestamp_start_seconds"), message.get("timestamp_end_seconds"))
                for message in primary_image
                if message.get("timestamp_start_seconds") is not None
                and message.get("timestamp_end_seconds") is not None
            ), None)
            secondary_times = [
                message.get("timestamp_seconds") for message in secondary_image
                if message.get("timestamp_seconds") is not None
            ]
            if primary_time_bounds and secondary_times:
                start, end = primary_time_bounds
                if max(secondary_times) < start or min(secondary_times) > end:
                    continue
            matches.extend(_adjacent_match_edges(
                primary_image, secondary_image, similarity_threshold,
            ))
    messages = _deduplicate_adjacent_messages(images, matches)
    return _rebuild_message_order(messages)
