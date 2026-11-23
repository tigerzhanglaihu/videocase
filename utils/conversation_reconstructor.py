"""Orchestrate UI filtering, message association, and conversation ordering."""

from __future__ import annotations

from statistics import median
from typing import Any

from utils.conversation_ordering import order_tracks
from utils.message_associator import associate_messages
from utils.text_matching import select_best_text
from utils.ui_filter import filter_fixed_ui_observations


def reconstruct_conversation(observations: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ordered canonical messages and unresolved frame intervals."""
    conversation, unresolved, _ = reconstruct_with_details(observations)
    return conversation, unresolved


def reconstruct_with_details(
    observations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reconstruct a conversation while leaving caller-owned raw observations intact."""
    filtered_observations, filtered_ui_count = filter_fixed_ui_observations(observations)
    tracks, frame_orders, offsets, offset_known, segment_by_frame, unresolved = associate_messages(filtered_observations)
    canonical = [_canonical_message(track, offsets, offset_known, segment_by_frame) for track in tracks]
    ordered_ids, order_diagnostics = order_tracks(tracks, frame_orders, canonical)

    conversation: list[dict[str, Any]] = []
    for message_id, track_id in enumerate(ordered_ids, start=1):
        message = canonical[track_id]
        message["message_id"] = message_id
        conversation.append(message)
    for item in order_diagnostics:
        track_id = item.pop("message_track")
        item["message_id"] = canonical[track_id].get("message_id")
        unresolved.append(item)

    details = {
        "method": "recognize_then_reconstruct_by_message_time_and_frame_order",
        "stages": {"frame_recognition": "completed", "conversation_reconstruction": "completed"},
        "message_count": len(conversation),
        "recognized_message_time_count": sum(message.get("time_status") == "RECOGNIZED" for message in conversation),
        "unknown_message_time_count": sum(message.get("time_status") == "UNKNOWN" for message in conversation),
        "filtered_fixed_ui_records": filtered_ui_count,
        "date_separator_observation_count": sum(len(item.get("date_separators", [])) for item in observations),
        "position_segments": len(set(segment_by_frame.values())),
        "unresolved_interval_count": sum(item.get("type") != "alignment_coverage" for item in unresolved),
        "alignment_coverage": next(
            (item.get("coverage") for item in unresolved if item.get("type") == "alignment_coverage"),
            {"verified": True, "gaps": []},
        ),
        "alignment_gaps": next(
            (item.get("gaps", []) for item in unresolved if item.get("type") == "alignment_coverage"),
            [],
        ),
        "time_conflict_count": sum(message.get("time_status") == "CONFLICT" for message in conversation),
        "video_timestamp_is_send_time": False,
    }
    return conversation, unresolved, details


def _canonical_message(track: dict[str, Any], offsets: dict[int, float],
                       offset_known: dict[int, bool], segment_by_frame: dict[int, int]) -> dict[str, Any]:
    items = track["observations"]
    selected = select_best_text(items)
    first = min(items, key=lambda item: float(item.get("timestamp") or 0.0))
    last = max(items, key=lambda item: float(item.get("timestamp") or 0.0))
    source_records = []
    global_y_values = []
    all_global_positions_known = True
    source_segments: set[int] = set()
    source_segment_counts: dict[int, int] = {}
    variants: list[str] = []
    time_observations: list[dict[str, Any]] = []
    recognized_time_keys: dict[int, dict[str, Any]] = {}
    date_contexts: list[str] = []
    for item in items:
        text = str(item.get("text", "")).strip()
        if text and text not in variants:
            variants.append(text)
        frame_index = int(item.get("frame_index", 0))
        source_records.append({
            "frame_index": frame_index,
            "frame_id": frame_index,
            "timestamp": item.get("timestamp"),
            "video_time": item.get("video_time", item.get("timestamp")),
            "bbox": item.get("bbox"),
            "screen_y": (item.get("bbox") or [None, None])[1],
            "global_y": item.get("global_y"),
            "global_position_known": bool(item.get("global_position_known", False)),
            "alignment_status": item.get("alignment_status"),
            "alignment_uncertainty_px": item.get("alignment_uncertainty_px"),
            "alignment_confidence": item.get("alignment_confidence"),
            "alignment_match_count": item.get("alignment_match_count"),
            "cross_frame_match_score": item.get("cross_frame_match_score"),
            "text": item.get("text"),
            "confidence": item.get("confidence"),
            "ocr_confidence": item.get("confidence"),
            "message_time": item.get("message_time"),
            "time_status": item.get("time_status", "UNKNOWN"),
            "time_source": item.get("time_source"),
            "date_context": item.get("date_context"),
        })
        if item.get("date_context") and item["date_context"] not in date_contexts:
            date_contexts.append(item["date_context"])
        if item.get("time_status") == "RECOGNIZED" and item.get("message_time"):
            from utils.message_time import parse_visible_time

            parsed_time = parse_visible_time(item["message_time"])
            if parsed_time:
                minute = parsed_time.get("minute_of_day")
                if minute is not None:
                    # Conflict detection keys on the clock value only. The same
                    # message can be observed with and without a visible date
                    # divider, and that must not turn a valid time into CONFLICT.
                    entry = recognized_time_keys.setdefault(minute, {
                        "raw": item["message_time"],
                        "date_context": None,
                        "minute_of_day": minute,
                    })
                    date_context = item.get("date_context") or parsed_time.get("date_context")
                    if date_context and not entry["date_context"]:
                        entry["date_context"] = date_context
            time_observations.append({
                "frame_index": frame_index,
                "frame_id": frame_index,
                "video_time": item.get("timestamp"),
                "message_time": item["message_time"],
                "date_context": item.get("date_context"),
                "source": item.get("time_source"),
            })
        bbox = item.get("bbox") or []
        if len(bbox) == 4 and offset_known.get(frame_index, False):
            global_y_values.append(float(bbox[1]) - offsets.get(frame_index, 0.0))
            segment = segment_by_frame.get(frame_index, 0)
            source_segments.add(segment)
            source_segment_counts[segment] = source_segment_counts.get(segment, 0) + 1
        else:
            all_global_positions_known = False

    source_frames = sorted({int(item.get("frame_index", 0)) for item in items})
    alignment_confidences = [float(item["alignment_confidence"]) for item in items
                             if item.get("alignment_confidence") is not None]
    cross_frame_scores = [float(item["cross_frame_match_score"]) for item in items
                          if item.get("cross_frame_match_score") is not None]
    alignment_support = [int(item.get("alignment_match_count") or 0) for item in items]
    if len(recognized_time_keys) == 1:
        time_status = "RECOGNIZED"
        resolved_time = next(iter(recognized_time_keys.values()))
        message_time = resolved_time["raw"]
        message_date_context = resolved_time["date_context"]
    elif len(recognized_time_keys) > 1:
        time_status, message_time, message_date_context = "CONFLICT", None, None
    else:
        time_status, message_time = "UNKNOWN", None
        message_date_context = date_contexts[-1] if date_contexts else None

    result = {
        "speaker": selected.get("speaker_role", "unknown"),
        "side": selected.get("side", "unknown"),
        "text": str(selected.get("text", "")).strip(),
        "confidence": float(selected.get("confidence") or 0.0),
        "ocr_confidence": float(selected.get("confidence") or 0.0),
        "alignment_confidence": (round(median(alignment_confidences), 4)
                                 if alignment_confidences else None),
        "cross_frame_match_score": (round(median(cross_frame_scores), 4)
                                    if cross_frame_scores else None),
        "alignment_support_count": max(alignment_support, default=0),
        "global_position_known": all_global_positions_known,
        "evidence_status": "multi_frame_repeat" if len(source_frames) > 1 else "single_observation",
        "observed_frame_count": len(source_frames),
        "source_frames": source_frames,
        "observed_frames": source_frames,
        "screen_y": (selected.get("bbox") or [None, None])[1],
        "first_seen": float(first.get("timestamp") or 0.0),
        "last_seen": float(last.get("timestamp") or 0.0),
        "source_observations": source_records,
        "text_variants": variants,
        "message_time": message_time,
        "time_status": time_status,
        "time_source": "date_separator" if time_status == "RECOGNIZED" else None,
        "date_context": message_date_context,
        "time_observations": time_observations,
        "conflicting_message_times": list(recognized_time_keys.values()) if time_status == "CONFLICT" else [],
        "order_confidence": ("high" if all_global_positions_known and len(source_segments) == 1 else
                             "medium" if len(items) > 1 else "low"),
    }
    if (global_y_values and all_global_positions_known
            and (len(source_segments) == 1 or max(global_y_values) - min(global_y_values) <= 60.0)):
        result["global_y"] = round(median(global_y_values), 2)
        result["position_segment"] = max(
            source_segment_counts, key=source_segment_counts.get,
        )
    return result
