"""Associate repeated per-frame message detections into conservative message tracks."""

from __future__ import annotations

from typing import Any

from utils.align import align_chat_observations
from utils.text_matching import is_compatible_text, text_similarity


def _box(message: dict[str, Any]) -> list[float] | None:
    value = message.get("bbox")
    return [float(part) for part in value] if isinstance(value, (list, tuple)) and len(value) == 4 else None


def _candidate_score(old: dict[str, Any], new: dict[str, Any], displacement: float | None,
                     frame_gap: int) -> tuple[float, float, float] | None:
    if old.get("speaker_role") != new.get("speaker_role") or old.get("side") != new.get("side"):
        return None
    old_text, new_text = str(old.get("text", "")), str(new.get("text", ""))
    if not is_compatible_text(old_text, new_text):
        return None
    similarity = text_similarity(old_text, new_text)
    old_box, new_box = _box(old), _box(new)
    if old_box is None or new_box is None:
        return None
    old_x, old_y, old_width, _ = old_box
    new_x, new_y, new_width, _ = new_box
    if abs(old_x + old_width / 2 - new_x - new_width / 2) > max(80, old_width * 0.6):
        return None
    if abs(old_width - new_width) > max(100, old_width * 0.9):
        return None
    if displacement is None and similarity < 0.96:
        return None
    expected_y = old_y + (displacement if displacement is not None else 0.0)
    y_error = abs(new_y - expected_y)
    y_tolerance = (min(150.0, 55.0 + frame_gap * 3) if displacement is not None
                   else min(45.0, 24.0 + frame_gap * 1.5))
    if y_error > y_tolerance:
        return None
    match_score = similarity * max(0.0, 1.0 - y_error / max(1.0, y_tolerance))
    return similarity, y_error, match_score


def associate_messages(
    observations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[int]], dict[int, float], dict[int, bool],
           dict[int, int], list[dict[str, Any]]]:
    """Return tracks, frame-local track order, global offsets, and unresolved motion."""
    frames = sorted(observations, key=lambda item: int(item.get("frame_index", 0)))
    if not frames:
        return [], [], {}, {}, {}, []

    alignment = align_chat_observations(frames, min_support=2, bridge_max_frames=4)
    offsets: dict[int, float] = {}
    offset_known: dict[int, bool] = {}
    segment_by_frame: dict[int, int] = {}
    unresolved: list[dict[str, Any]] = []
    segment_id = 0
    first_index = int(frames[0].get("frame_index", 0))
    first_alignment = alignment["frames"][first_index]
    offsets[first_index] = float(first_alignment["local_offset"])
    offset_known[first_index] = bool(first_alignment["position_known"])
    segment_by_frame[first_index] = segment_id
    for previous, current in zip(frames, frames[1:]):
        old_index, new_index = int(previous.get("frame_index", 0)), int(current.get("frame_index", 0))
        current_alignment = alignment["frames"][new_index]
        old_alignment = alignment["frames"][old_index]
        current_state = current_alignment["state"]
        anchor_index = current_state.get("anchor_frame_index")
        if current_alignment["position_known"]:
            segment_by_frame[new_index] = 0
        elif (current_state.get("relative_known") and anchor_index in segment_by_frame):
            segment_by_frame[new_index] = segment_by_frame[int(anchor_index)]
        else:
            segment_id += 1
            segment_by_frame[new_index] = segment_id
        same_position_segment = segment_by_frame.get(old_index) == segment_by_frame.get(new_index)
        is_resolved = bool(same_position_segment and current_state.get("relative_known"))
        shift = {
            "resolved": is_resolved,
            "displacement_y": float(current_alignment["local_offset"])
            - float(old_alignment["local_offset"])
            if is_resolved else None,
            "matches": int(current_state.get("support", 0)),
            "alignment_status": current_state.get("status"),
            "uncertainty_px": current_state.get("uncertainty_px", 0.0),
        }
        offsets[new_index] = float(current_alignment["local_offset"])
        if not shift["resolved"]:
            # Start a new local segment only when no measured link reaches the
            # current frame. A failed absolute origin can still have reliable
            # relative positions inside a later segment.
            unresolved.append({"from_frame": old_index, "to_frame": new_index,
                               "reason": "uncertain_cross_frame_alignment",
                               "match_count": shift["matches"],
                               "alignment_status": shift["alignment_status"],
                               "uncertainty_px": shift["uncertainty_px"]})
        offset_known[new_index] = bool(current_alignment["position_known"])

    for frame in frames:
        frame_index = int(frame.get("frame_index", 0))
        for message_index, message in enumerate(frame.get("messages", [])):
            global_y = alignment["global_y"].get((frame_index, message_index))
            position_known = offset_known.get(frame_index, False)
            if global_y is not None and position_known:
                message["global_y"] = global_y
                message["global_position_known"] = True
                state = alignment["frames"][frame_index]["state"]
                message["alignment_status"] = state["status"]
                message["alignment_uncertainty_px"] = state.get("uncertainty_px", 0.0)
                message["alignment_confidence"] = state.get("confidence")
                message["alignment_match_count"] = state.get("support", 0)
            else:
                # Unknown local positions must not escape as usable global Y.
                message.pop("global_y", None)
                message["global_position_known"] = False
                state = alignment["frames"][frame_index]["state"]
                message["alignment_status"] = state["status"]
                message["alignment_uncertainty_px"] = state.get("uncertainty_px", 0.0)
                message["alignment_confidence"] = state.get("confidence")
                message["alignment_match_count"] = state.get("support", 0)

    tracks: list[dict[str, Any]] = []
    frame_orders: list[list[int]] = []
    for frame in frames:
        frame_index = int(frame.get("frame_index", 0))
        messages = sorted(frame.get("messages", []), key=lambda item: (
            (_box(item) or [0, 0, 0, 0])[1], (_box(item) or [0, 0, 0, 0])[0]
        ))
        candidates: list[tuple[float, float, float, int, int]] = []
        for message_pos, message in enumerate(messages):
            for track_id, track in enumerate(tracks):
                last = track["observations"][-1]
                last_frame_index = int(last.get("frame_index", 0))
                gap = frame_index - last_frame_index
                if gap <= 0 or gap > 12:
                    continue
                same_position_segment = (
                    segment_by_frame.get(last_frame_index) == segment_by_frame.get(frame_index)
                )
                displacement = (
                    offsets[frame_index] - offsets[last_frame_index]
                    if same_position_segment else None
                )
                score = _candidate_score(last, message, displacement, gap)
                if score is not None:
                    candidates.append((-score[0], score[1], -score[2], track_id, message_pos))

        used_tracks: set[int] = set()
        used_messages: set[int] = set()
        matched_track_for_message: dict[int, int] = {}
        for _, _, negative_match_score, track_id, message_pos in sorted(candidates):
            if track_id in used_tracks or message_pos in used_messages:
                continue
            messages[message_pos]["cross_frame_match_score"] = -negative_match_score
            tracks[track_id]["observations"].append(messages[message_pos])
            used_tracks.add(track_id)
            used_messages.add(message_pos)
            matched_track_for_message[message_pos] = track_id

        track_by_message_id: dict[int, int] = {}
        for message_pos, message in enumerate(messages):
            if message_pos in matched_track_for_message:
                track_id = matched_track_for_message[message_pos]
            else:
                track_id = len(tracks)
                tracks.append({"observations": [message]})
            track_by_message_id[id(message)] = track_id
        frame_orders.append([track_by_message_id[id(message)] for message in messages])
    unresolved.append({
        "type": "alignment_coverage",
        "coverage": alignment["coverage"],
        "gaps": alignment["gaps"],
    }) if alignment["gaps"] or not alignment["coverage"]["verified"] else None
    return tracks, frame_orders, offsets, offset_known, segment_by_frame, unresolved
