"""Rebuild chat messages from adjacent image OCR results."""

from __future__ import annotations

import re
from datetime import datetime
from statistics import median
from typing import Any


_WHITESPACE_RE = re.compile(r"\s+")
_TIME_ONLY_RE = re.compile(r"^(\d{1,2})[:：](\d{2})(?:[:：](\d{2}))?$")
_UNKNOWN_TIMES = {"none", "null", "unknown"}
_UNKNOWN_TIME_LABEL = "未找到上下文时间"
_MIN_FUZZY_TEXT_LENGTH = 10
_MIN_FUZZY_SIMILARITY = 0.88


def _normalize_message_text(value: Any) -> str:
    """Ignore whitespace only; punctuation, case, and wording remain significant."""
    return _WHITESPACE_RE.sub("", str(value or ""))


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
    scores: list[list[tuple[int, int, int, int]]] = [
        [((0, 0, 0, 0)) for _ in range(right_count + 1)] for _ in range(left_count + 1)
    ]
    # Each bit represents an edge common to all optimal alignments for that cell.
    required_edges = [[0 for _ in range(right_count + 1)] for _ in range(left_count + 1)]

    left_texts = [_normalize_message_text(message.get("content")) for message in left]
    right_texts = [_normalize_message_text(message.get("content")) for message in right]
    exact_left = {
        i for i, message in enumerate(left)
        if left_texts[i] and any(
            left_texts[i] == right_texts[j]
            and message.get("msg_type") == right[j].get("msg_type")
            for j in range(right_count)
        )
    }
    exact_right = {
        j for j, message in enumerate(right)
        if right_texts[j] and any(
            right_texts[j] == left_texts[i]
            and message.get("msg_type") == left[i].get("msg_type")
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
        sender = str(left_message.get("sender") or "").strip()
        if not sender or sender.casefold() in {"unknown", "未识别"}:
            continue
        for j, right_message in enumerate(right):
            if j in exact_right:
                continue
            if (left_message.get("msg_type") != right_message.get("msg_type")
                    or sender != str(right_message.get("sender") or "").strip()):
                continue
            left_time = left_message.get("_original_send_time")
            right_time = right_message.get("_original_send_time")
            if left_time and right_time and left_time != right_time:
                continue
            similarity = _fuzzy_similarity(
                left_texts[i], right_texts[j], similarity_threshold,
            )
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
            known_senders = {"", "unknown", "未识别"}
            sender_confirms = (
                left_sender == right_sender
                and left_sender.casefold() not in known_senders
            )
            left_send_time = left_msg.get("_original_send_time")
            right_send_time = right_msg.get("_original_send_time")
            time_confirms = not (
                left_send_time and right_send_time and left_send_time != right_send_time
            )
            exact_match = bool(
                left_text and left_text == right_text and same_type
                and sender_confirms and time_confirms
            )
            fuzzy_score = fuzzy_edges.get((i - 1, j - 1))
            if exact_match or (fuzzy_score is not None and same_type):
                prior = scores[i - 1][j - 1]
                match_score = (
                    prior[0] + 1,
                    prior[1] + int(exact_match),
                    prior[2] + int(left_msg.get("sender") == right_msg.get("sender")),
                    prior[3] + (1000 if exact_match else fuzzy_score or 0),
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
            content = str(item.get("content") or "").strip()
            normalized = _normalize_message_text(content)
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
        if primary.get("sequence_role") != "primary":
            selected_variant = max(
                content_variants.values(),
                key=lambda item: (
                    item["count"], item["confidence"],
                    tuple(-value for value in item["first_seen"]),
                ),
            )
            primary["content"] = selected_variant["content"]

        observed_times = sorted({
            item["_original_send_time"] for item in group
            if item.get("_original_send_time")
        })
        primary_send_time = next((
            item["_original_send_time"] for item in group
            if item.get("sequence_role") == "primary"
            and item.get("_original_send_time")
        ), None)
        if primary_send_time:
            primary["_send_time"] = primary_send_time
            primary["_timestamp_status"] = "RECOGNIZED"
            primary["timestamp"] = primary_send_time
        elif len(observed_times) == 1:
            primary["_send_time"] = observed_times[0]
            primary["_timestamp_status"] = "RECOGNIZED"
            primary["timestamp"] = observed_times[0]
        elif len(observed_times) > 1:
            primary["_send_time"] = None
            primary["_timestamp_status"] = "CONFLICT"
            primary["_conflicting_timestamps"] = observed_times
            primary["timestamp"] = _UNKNOWN_TIME_LABEL
        else:
            primary["_send_time"] = None
            primary["_timestamp_status"] = "UNKNOWN"
            primary["timestamp"] = _UNKNOWN_TIME_LABEL

        all_sources = [source for item in group for source in item["_sources"]]
        all_sources.sort(key=lambda item: (
            item["source_image_index"], item["source_index"],
        ))
        primary["_sources"] = all_sources
        primary["_member_message_ids"] = [item["_message_id"] for item in group]
        primary["_canonical_id"] = len(canonical)
        canonical.append(primary)
    return canonical


def _time_sort_key(value: str) -> tuple[int, Any] | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
    if parsed is not None:
        seconds = parsed.hour * 3600 + parsed.minute * 60 + parsed.second
        seconds += parsed.microsecond / 1_000_000
        return 0, parsed.date().toordinal() * 86400 + seconds

    match = _TIME_ONLY_RE.fullmatch(value)
    if match:
        hour, minute, second = (int(part or 0) for part in match.groups())
        if hour <= 23 and minute <= 59 and second <= 59:
            return 1, hour * 3600 + minute * 60 + second
    return 2, _WHITESPACE_RE.sub("", value)


def _source_key(message: dict[str, Any]) -> tuple[int, int]:
    return message["_source_image"], message["_source_index"]


def _relative_order_position(
    previous_rank: int | None,
    next_rank: int | None,
    timed_count: int,
) -> float:
    if previous_rank is not None and next_rank is not None:
        return (previous_rank + next_rank) / 2.0
    if previous_rank is not None:
        return previous_rank + 0.5
    if next_rank is not None:
        return next_rank - 0.5
    return timed_count / 2.0


def _rebuild_message_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort trusted times first and insert unknown-time messages by observed order."""
    if not messages:
        return []

    timed_messages = [message for message in messages if message.get("_send_time")]
    timed_messages.sort(key=lambda item: (
        _time_sort_key(item["_send_time"]), _source_key(item),
    ))
    rank_by_id = {message["_canonical_id"]: rank for rank, message in enumerate(timed_messages)}
    timed_count = len(timed_messages)

    image_sequences: dict[int, list[tuple[int, int]]] = {}
    source_timed: list[tuple[tuple[int, int], int]] = []
    for message in messages:
        canonical_id = message["_canonical_id"]
        for source in message["_sources"]:
            image_index = source["source_image_index"]
            source_index = source["source_index"]
            image_sequences.setdefault(image_index, []).append((source_index, canonical_id))
            if canonical_id in rank_by_id:
                source_timed.append(((image_index, source_index), rank_by_id[canonical_id]))
    for sequence in image_sequences.values():
        sequence.sort()
    source_timed.sort(key=lambda item: item[0])

    ordering_position: dict[int, float] = {
        message["_canonical_id"]: float(rank)
        for rank, message in enumerate(timed_messages)
    }
    for message in messages:
        canonical_id = message["_canonical_id"]
        if canonical_id in rank_by_id:
            continue
        positions: list[float] = []
        for source in message["_sources"]:
            sequence = image_sequences[source["source_image_index"]]
            local_position = next(
                index for index, (source_index, _) in enumerate(sequence)
                if source_index == source["source_index"]
            )
            previous_rank = next((
                rank_by_id[item_id]
                for _, item_id in reversed(sequence[:local_position])
                if item_id in rank_by_id
            ), None)
            next_rank = next((
                rank_by_id[item_id]
                for _, item_id in sequence[local_position + 1:]
                if item_id in rank_by_id
            ), None)
            if previous_rank is not None or next_rank is not None:
                positions.append(_relative_order_position(previous_rank, next_rank, timed_count))

        if not positions:
            source_position = _source_key(message)
            previous_rank = next((rank for key, rank in reversed(source_timed) if key < source_position), None)
            next_rank = next((rank for key, rank in source_timed if key > source_position), None)
            if previous_rank is not None or next_rank is not None:
                positions.append(_relative_order_position(previous_rank, next_rank, timed_count))

        ordering_position[canonical_id] = median(positions) if positions else timed_count / 2.0

    ordered = sorted(messages, key=lambda item: (
        ordering_position[item["_canonical_id"]],
        item.get("timestamp_seconds") is None,
        item.get("timestamp_seconds") if item.get("timestamp_seconds") is not None else 0.0,
        _source_key(item),
    ))
    result: list[dict[str, Any]] = []
    for message in ordered:
        public_message = {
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
        if message.get("_conflicting_timestamps"):
            public_message["conflicting_timestamps"] = message["_conflicting_timestamps"]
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
