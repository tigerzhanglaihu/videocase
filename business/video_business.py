"""Business orchestration for baseline and experimental chat-video OCR."""

from __future__ import annotations

import re
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from business.classifier_frames import classify_video
from utils.chat_frame import read_image
from utils.chat_recognition import recognize_chat_frame
from utils.classifier import Classification
from utils.frame_sort import frame_file_sort_key
from utils.config import load_profile
from utils.extractor import inspect_video, iter_sampled_frames
from utils.filter_chat_keyframes import (
    filter_chat_keyframes_bidirectional as filter_directional_keyframes,
    is_blurry,
    is_chat_observation,
    observe_chat_frame_visual,
)
from utils.image_dedup import filter_similar_images
from utils.merge_chat_json import ChatJsonMerger
from utils.merge_long_image import merge_chat_images, plan_chat_stitching
from utils.ocr_frame import ocr_frame
from utils.ocr_long_chat import ocr_long_pic
from utils.run_artifacts import KeyframeRunLog
from utils.updown_check import calculate_chat_ui_bounds, crop_chat_frames
from utils.video_ffmpeg import extract_coherent_keyframes_ffmpeg

_PLATFORMS = {"WECHAT", "QQ", "TELEGRAM", "GENERIC"}


def process_video(
    input_path: str | Path,
    platform: str | None = None,
    debugflag: bool = False,
) -> dict[str, Any]:
    """Classify a video, select chat keyframes, and return the OCR summary."""
    path = Path(input_path)
    _validate_input(path)
    run_log = KeyframeRunLog(path)
    manifest_classification: dict[str, Any] | None = None
    try:
        video = inspect_video(path)
        classification = classify_video(str(path), debug=debugflag)
        if classification.type == "CHAT" and platform:
            selected_platform = platform.upper()
            if selected_platform not in _PLATFORMS:
                raise ValueError(f"Unsupported chat platform: {selected_platform}")
            classification = replace(classification, platform=selected_platform)
        manifest_classification = classification.to_dict()
        manifest_classification.pop("recipient", None)
        frame_count = int(video.get("frame_count") or 0)
        classifier_frame_count = min(3, frame_count) if frame_count > 0 else 3
        result = _new_result(path, video, classification, classifier_frame_count)

        if classification.type == "CHAT":
            if classification.chat_top_ratio is None or classification.chat_bottom_margin_ratio is None:
                raise ValueError("聊天视频缺少初始帧正文边界")
            chat_result = _generate_chat_frame_artifacts(
                path=path,
                platform=classification.platform,
                recipient=classification.recipient,
                chat_top_ratio=classification.chat_top_ratio,
                chat_bottom_margin_ratio=classification.chat_bottom_margin_ratio,
                run_log=run_log,
                debugflag=debugflag,
            )
            _apply_chat_result(result, chat_result, classification.platform)
        else:
            result["processing"] = {
                "status": "SKIPPED",
                "reason": f"No CHAT extraction is configured for {classification.type}.",
            }

        run_log.finish("completed", manifest_classification)
        return result
    except Exception as exc:
        run_log.finish("failed", manifest_classification,
                       error_type=type(exc).__name__)
        raise

def _generate_chat_frame_artifacts(
    *,
    path: Path,
    platform: str,
    recipient: str | None,
    chat_top_ratio: float,
    chat_bottom_margin_ratio: float,
    run_log: KeyframeRunLog,
    debugflag: bool,
) -> dict[str, Any]:
    """Extract chat keyframes and reconcile long-image and single-frame OCR in memory."""
    profile = load_profile(platform)
    sample_fps = float(profile.get("sample_fps") or 0)
    if sample_fps <= 0:
        raise ValueError(f"平台 {platform} 的 sample_fps 必须为正数")

    frames_dir = run_log.stage_dir("frames")
    extraction = extract_coherent_keyframes_ffmpeg(
        video_path=str(path),
        output_dir=str(frames_dir),
        sample_fps=sample_fps,
        debug=debugflag,
    )
    sampled_frame_count = extraction.processed_frames
    valid_frames_dir = run_log.stage_dir("valid_frames")
    for index, frame_path in enumerate(sorted(frames_dir.iterdir(), key=frame_file_sort_key)):
        if not frame_path.is_file():
            continue
        try:
            image = read_image(frame_path)
        except ValueError:
            continue
        frame_index, timestamp = _frame_identity(frame_path, index)
        observation = observe_chat_frame_visual(image, frame_index, timestamp)
        if is_chat_observation(observation, image.shape, source=frame_path.name):
            shutil.copy2(frame_path, valid_frames_dir / frame_path.name)

    # 只有完整截图能校验上下栏。通过后统一裁剪，后续视觉算法只处理正文。
    crop = crop_chat_frames(
        valid_frames_dir, debug_flag=debugflag,
        margin_ratios=(chat_top_ratio, chat_bottom_margin_ratio),
    )
    bounds = crop["bounds"]
    cropped_dir = Path(crop["output_dir"])
    if not (recipient or "").strip():
        reference = read_image(valid_frames_dir / crop["reference_frame"])
        recipient = calculate_chat_ui_bounds(reference, with_recipient=True).get("recipient")

    blurry_names = {
        path.name for path in cropped_dir.iterdir()
        if path.is_file() and is_blurry(
            read_image(path), debug=debugflag, frame_name=path.name,
        )["is_blurry"]
    }
    deduplicated_dir = run_log.stage_dir("deduplicated_frames")
    dedup_summary = filter_similar_images(
        cropped_dir,
        deduplicated_dir,
        similarity_threshold=0.95,
        debug=debugflag,
        excluded_names=blurry_names,
    )
    up_frames = filter_directional_keyframes(
        deduplicated_dir,
        run_log.stage_dir("forward_frames"),
        scroll_type="up",
        debug=debugflag,
    )
    down_frames = filter_directional_keyframes(
        deduplicated_dir,
        run_log.stage_dir("reverse_frames"),
        scroll_type="down",
        debug=debugflag,
    )
    # 两路均按时间正序追踪气泡，长图扩展方向由实际位移独立决定。
    margins = {"top_margin_ratio": 0.0, "bottom_margin_ratio": 0.0}
    forward_plan = plan_chat_stitching(up_frames, **margins)
    reverse_plan = plan_chat_stitching(down_frames, reuse=forward_plan, **margins)
    # 只有两路证据同分时才用帧数打破平局。单帧、无接缝时也保留可用画面。
    if (forward_plan.rank, len(up_frames)) > (reverse_plan.rank, len(down_frames)):
        primary_frames, secondary_frames = up_frames, down_frames
        primary_scan, secondary_scan = "forward", "reverse"
        primary_plan = forward_plan
    else:
        primary_frames, secondary_frames = down_frames, up_frames
        primary_scan, secondary_scan = "reverse", "forward"
        primary_plan = reverse_plan
    primary_frames = sorted(primary_frames, key=frame_file_sort_key)
    secondary_frames = sorted(secondary_frames, key=frame_file_sort_key)
    # direction 保留原来的筛帧标签，避免改变已有 OCR 记录的字段语义。
    primary_meta = {
        "sequence_role": "primary", "scan_direction": primary_scan,
        "direction": "up" if primary_scan == "forward" else "down",
    }
    secondary_meta = {
        "sequence_role": "secondary", "scan_direction": secondary_scan,
        "direction": "up" if secondary_scan == "forward" else "down",
    }

    primary_ocr: list[dict[str, Any]] = []
    frame_ocr: list[dict[str, Any]] = []
    merge_summary: dict[str, Any] | None = None
    long_image_dir = run_log.stage_dir("long_images")
    if primary_frames:
        merge_summary = merge_chat_images(
            path=primary_frames[0].parent,
            type="auto",
            plan=primary_plan,
            merge_dir=long_image_dir,
            source_y_offset=bounds["top_y"],
            **margins,
            debug=debugflag,
        )
        mappings_by_image = {
            item["merged_image"]: item["sources"]
            for item in merge_summary.get("source_mappings", [])
        }
        source_identity = {
            frame_path.name: _frame_identity(frame_path, index)
            for index, frame_path in enumerate(primary_frames)
        }
        # 只有实际接缝一致向上扩展时才反转分段。图内仍按从上到下识别。
        primary_meta["merge_direction"] = merge_summary["direction"]
        merged_images = merge_summary["merged_images"]
        if merge_summary["direction"] == "up":
            merged_images = merged_images[::-1]
        for merged_path_string in merged_images:
            merged_path = Path(merged_path_string)
            # 长图坐标直接对应 source_mappings 的 y_start / y_end。
            record = ocr_long_pic(
                merged_path, recipient=recipient, platform=platform, debug=debugflag,
            )
            source = record.get("source") if isinstance(record.get("source"), dict) else {}
            record["source"] = {**source, **primary_meta}
            source_ranges = mappings_by_image.get(merged_path.name, [])
            range_times = [source_identity[item["source_file"]][1]
                           for item in source_ranges
                           if item.get("source_file") in source_identity]
            record["source"].update({
                "timestamp_start_seconds": min(range_times) if range_times else None,
                "timestamp_end_seconds": max(range_times) if range_times else None,
            })
            for message in record.get("messages", []):
                position = message.get("position")
                center_y = (
                    float(position[1]) + float(position[3]) / 2
                    if isinstance(position, (list, tuple)) and len(position) >= 4
                    else None
                )
                source_range = next((item for item in source_ranges
                                     if center_y is not None
                                     and item["y_start"] <= center_y < item["y_end"]), None)
                if source_range is None:
                    continue
                source_name = source_range["source_file"]
                frame_index, timestamp_seconds = source_identity.get(source_name, (None, None))
                message.update({
                    "source_file": source_name,
                    "ocr_source_file": merged_path.name,
                    "frame_index": frame_index,
                    "timestamp_seconds": timestamp_seconds,
                    **primary_meta,
                })
            primary_ocr.append(record)

    # 正反向关键帧按原始文件名去重，保留双向归属。
    frame_paths = {p.name: p for p in secondary_frames}
    frame_paths.update({p.name: p for p in primary_frames})
    primary_names = {p.name for p in primary_frames}
    forward_names = {p.name for p in up_frames}
    reverse_names = {p.name for p in down_frames}
    for index, frame_path in enumerate(sorted(frame_paths.values(), key=frame_file_sort_key)):
        frame_meta = dict(primary_meta if frame_path.name in primary_names else secondary_meta)
        # 单帧不是长图，不携带长图拼接方向。
        frame_meta.pop("merge_direction", None)
        frame_meta["scan_directions"] = [
            direction for direction, names in (
                ("forward", forward_names), ("reverse", reverse_names)
            ) if frame_path.name in names
        ]
        record = ocr_frame(
            frame_path, recipient=recipient, platform=platform,
            crop_bounds=bounds, debug=debugflag,
        )
        source = record.get("source") if isinstance(record.get("source"), dict) else {}
        frame_index, timestamp_seconds = _frame_identity(frame_path, index)
        record["source"] = {
            **source,
            "frame_index": frame_index,
            "timestamp_seconds": timestamp_seconds,
            **frame_meta,
        }
        for message in record.get("messages", []):
            message.update({
                "source_file": frame_path.name,
                "ocr_source_file": frame_path.name,
                "frame_index": frame_index,
                "timestamp_seconds": timestamp_seconds,
                **frame_meta,
            })
        frame_ocr.append(record)

    merger = ChatJsonMerger()
    if debugflag:
        json_dir = run_log.stage_dir("long_images").parent / "merge_json"
        merger.save_json(primary_ocr, json_dir, prefix="mergn", debug_flag=debugflag)
        merger.save_json(frame_ocr, json_dir, prefix="fram", debug_flag=debugflag)

    merged_result = merger.merge(
        primary_records=primary_ocr,
        frame_records=frame_ocr,
        debug_flag=debugflag,
    )
    if debugflag:
        merger.save_json([merged_result], json_dir, prefix="result", debug_flag=debugflag)

    messages = merged_result["messages"]
    reconstruction = {key: value for key, value in merged_result.items() if key != "messages"}
    frame_records = [*primary_ocr, *frame_ocr]
    return {
        "conversation": messages,
        "observations": frame_records,
        "reconstruction": reconstruction,
        "quality": {
            "sampled_frames": sampled_frame_count,
            "ffmpeg_keyframes": extraction.saved_keyframes,
            "cropped_frames": crop["cropped_count"],
            "crop_bounds": bounds,
            "crop_bounds_source": crop["bounds_source"],
            "blurry_frames": len(blurry_names),
            "preprocessed_chat_frames": int(dedup_summary["kept"]),
            "ocr_frames": len(frame_records),
            "primary_ocr_count": len(primary_ocr),
            "frame_ocr_count": len(frame_ocr),
            "up_keyframes": len(up_frames),
            "down_keyframes": len(down_frames),
            "keyframes": len(up_frames) + len(down_frames),
            "primary_keyframes": len(primary_frames),
            "secondary_keyframes": len(secondary_frames),
            "primary_scan": primary_scan if primary_frames else None,
            "merge_direction": merge_summary["direction"] if merge_summary else None,
            "forward_overlap_rate": forward_plan.success_rate,
            "reverse_overlap_rate": reverse_plan.success_rate,
            "long_images": len(merge_summary["merged_images"]) if merge_summary else 0,
            "long_image_breaks": (
                merge_summary["summary"]["break_count"] if merge_summary else 0
            ),
            "message_count": len(messages),
        },
    }


def _frame_identity(path: Path, fallback_index: int) -> tuple[int, float]:
    match = re.fullmatch(r"frame_(\d+)_(\d+(?:\.\d+)?)s", path.stem)
    if match:
        return int(match.group(1)), float(match.group(2))
    return fallback_index, 0.0


def _validate_input(path: Path) -> None:
    """Validate the local video input and supported container suffix."""
    if not path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {path}")
    if path.suffix.lower() not in {".mp4", ".mov"}:
        raise ValueError("Only MP4 and MOV video files are supported.")


def _new_result(
    path: Path,
    video: dict[str, Any],
    classification: Classification,
    classifier_frame_count: int,
) -> dict[str, Any]:
    public_video = {key: value for key, value in video.items() if key != "path"}
    public_video["filename"] = path.name
    return {
        "video": public_video,
        "classification": classification.to_dict(),
        "conversation": [],
        "observations": [],
        "quality": {
            "classifier_frames": classifier_frame_count,
            "sampled_frames": 0,
            "ocr_frames": 0,
            "unresolved_intervals": [],
        },
    }


def _apply_chat_result(result: dict[str, Any], chat_result: dict[str, Any], platform: str) -> None:
    result["conversation"] = chat_result["conversation"]
    result["observations"] = chat_result["observations"]
    result["quality"].update(chat_result["quality"])
    if "reconstruction" in chat_result:
        result["reconstruction"] = chat_result["reconstruction"]
    result["processing"] = {"status": "COMPLETED", "profile": platform}


def _process_chat(
    *,
    path: Path,
    video: dict[str, Any],
    platform: str,
    preflight_frames: list[tuple[int, float, Any]],
    preflight_observations: dict[int, dict[str, Any]],
    debug: bool,
    run_log: KeyframeRunLog,
    keyframe_experiment: bool,
) -> dict[str, Any]:
    """Run one full-OCR or keyframe-experiment pass through the same reconstructor."""
    from utilsBk.align import align_chat_observations
    from utilsBk.conversation_reconstructor import reconstruct_with_details
    from utilsBk.frame_analyzer import analyze_frames
    from utilsBk.keyframe_selector import choose_supplement_frames, select_keyframes

    profile = load_profile(platform)
    cached_frames = {frame_index: frame for frame_index, _, frame in preflight_frames}
    preflight = deepcopy(preflight_observations)
    available_indices: list[int] = []
    selector_details: dict[str, Any] = {"selected_indices": [], "reasons": {}}

    if keyframe_experiment:
        analyses = analyze_frames(iter_sampled_frames(
            path, video, profile["sample_fps"], cached_frames
        ))
        available_indices = [int(item["frame_index"]) for item in analyses]
        selector_details = select_keyframes(
            analyses,
            max_gap_samples=max(2, round(float(profile["sample_fps"]))),
        )
        selected_indices = set(selector_details["selected_indices"])
        # Classifier OCR is already paid for and also contains useful alignment evidence.
        selected_indices.update(preflight)
        observations_by_index: dict[int, dict[str, Any]] = dict(preflight)
        _recognize_selected_frames(
            path, video, profile["sample_fps"], cached_frames, selected_indices,
            observations_by_index, run_log,
        )

        initial_indices = sorted(observations_by_index)
        supplemented_indices: list[int] = []
        for _ in range(len(available_indices)):
            if not observations_by_index:
                break
            alignment = align_chat_observations(
                [observations_by_index[index] for index in sorted(observations_by_index)],
                min_support=2,
                bridge_max_frames=4,
            )
            uncertain_indices = [
                frame_index for frame_index, state in alignment["frames"].items()
                if (state["state"].get("status") != "origin"
                    and not state["state"].get("relative_known", False))
            ]
            supplements = choose_supplement_frames(
                available_indices, observations_by_index, uncertain_indices
            )
            if not supplements:
                break
            before = len(observations_by_index)
            _recognize_selected_frames(
                path, video, profile["sample_fps"], cached_frames, set(supplements),
                observations_by_index, run_log,
            )
            added = sorted(set(observations_by_index) - set(initial_indices) - set(supplemented_indices))
            supplemented_indices.extend(added)
            if len(observations_by_index) == before:
                break
    else:
        observations_by_index = dict(preflight)
        observations_by_index = deepcopy(observations_by_index)
        for frame_index, timestamp, frame in iter_sampled_frames(
            path, video, profile["sample_fps"], cached_frames
        ):
            available_indices.append(frame_index)
            run_log.save_frame("analysis", frame_index, timestamp, frame)
            observation = observations_by_index.get(frame_index)
            if observation is None:
                observation = recognize_chat_frame(frame, frame_index, timestamp)
                observations_by_index[frame_index] = observation
            else:
                observation["timestamp"] = timestamp
                observation["video_time"] = timestamp

    if keyframe_experiment and not available_indices:
        available_indices = sorted(observations_by_index)
    observations = [observations_by_index[index] for index in sorted(observations_by_index)]
    conversation, unresolved_intervals, reconstruction = reconstruct_with_details(observations)
    unresolved_public = [item for item in unresolved_intervals
                         if item.get("type") != "alignment_coverage"]
    alignment_coverage = reconstruction.get("alignment_coverage")
    quality: dict[str, Any] = {
        "sampled_frames": len(available_indices),
        "ocr_frames": len(observations),
        "unresolved_intervals": unresolved_public,
        "alignment_coverage": alignment_coverage,
    }
    if keyframe_experiment:
        quality["keyframe_experiment"] = {
            "enabled": True,
            "candidate_frames": len(available_indices),
            "initial_keyframes": len(selector_details["selected_indices"]),
            "initial_ocr_frames": len(initial_indices),
            "reused_classifier_observations": len(preflight),
            "supplemented_frames": len(supplemented_indices),
            "final_ocr_frames": len(observations),
            "ocr_frame_ratio": round(len(observations) / max(1, len(available_indices)), 4),
            "selected_frame_indices": sorted(observations_by_index),
            "selector_reasons": selector_details["reasons"],
        }
    if debug:
        quality["debug"] = {
            "classifier_frame_indices": sorted(cached_frames),
            "analysis_frame_indices": sorted(observations_by_index),
            "keyframe_initial_indices": selector_details["selected_indices"],
            "supplemented_frame_indices": sorted(supplemented_indices) if keyframe_experiment else [],
        }
    return {
        "conversation": conversation,
        "observations": observations,
        "reconstruction": reconstruction,
        "quality": quality,
    }


def _recognize_selected_frames(
    path: Path,
    video: dict[str, Any],
    sample_fps: float,
    cached_frames: dict[int, Any],
    selected_indices: set[int],
    observations_by_index: dict[int, dict[str, Any]],
    run_log: KeyframeRunLog,
) -> None:
    if not selected_indices:
        return
    for frame_index, timestamp, frame in iter_sampled_frames(
        path, video, sample_fps, cached_frames
    ):
        if frame_index not in selected_indices:
            continue
        run_log.save_frame("analysis", frame_index, timestamp, frame)
        observation = observations_by_index.get(frame_index)
        if observation is None:
            observations_by_index[frame_index] = recognize_chat_frame(frame, frame_index, timestamp)
        else:
            observation["timestamp"] = timestamp
            observation["video_time"] = timestamp


def _comparison_result(baseline: dict[str, Any], experiment: dict[str, Any]) -> dict[str, Any]:
    baseline_messages = baseline["conversation"]
    experiment_messages = experiment["conversation"]
    matched = _match_conversations(baseline_messages, experiment_messages)
    baseline_count = len(baseline_messages)
    experiment_count = len(experiment_messages)
    recall = matched / baseline_count if baseline_count else (1.0 if not experiment_count else 0.0)
    precision = matched / experiment_count if experiment_count else (1.0 if not baseline_count else 0.0)
    baseline_ocr = int(baseline["quality"]["ocr_frames"])
    experiment_ocr = int(experiment["quality"]["ocr_frames"])
    return {
        "reference": "full_ocr_baseline",
        "baseline": {
            "message_count": baseline_count,
            "ocr_frames": baseline_ocr,
            "conversation": baseline_messages,
        },
        "experiment": {
            "message_count": experiment_count,
            "ocr_frames": experiment_ocr,
            "conversation": experiment_messages,
            "quality": experiment["quality"]["keyframe_experiment"],
        },
        "metrics": {
            "matched_messages": matched,
            "recall_against_full_ocr": round(recall, 4),
            "precision_against_full_ocr": round(precision, 4),
            "ocr_frame_reduction_ratio": round(
                max(0, baseline_ocr - experiment_ocr) / max(1, baseline_ocr), 4
            ),
        },
    }


def _match_conversations(baseline: list[dict[str, Any]], experiment: list[dict[str, Any]]) -> int:
    from utils.text_matching import is_compatible_text, text_similarity

    candidates: list[tuple[float, int, int]] = []
    for baseline_index, expected in enumerate(baseline):
        expected_speaker = expected.get("speaker", "unknown")
        expected_side = expected.get("side", "unknown")
        for experiment_index, actual in enumerate(experiment):
            if (actual.get("speaker", "unknown") != expected_speaker
                    or actual.get("side", "unknown") != expected_side
                    or not is_compatible_text(expected.get("text"), actual.get("text"))):
                continue
            expected_time = expected.get("message_time") if expected.get("time_status") == "RECOGNIZED" else None
            actual_time = actual.get("message_time") if actual.get("time_status") == "RECOGNIZED" else None
            if expected_time and actual_time and expected_time != actual_time:
                continue
            candidates.append((text_similarity(expected.get("text"), actual.get("text")),
                               baseline_index, experiment_index))
    used_baseline: set[int] = set()
    used_experiment: set[int] = set()
    for _, baseline_index, experiment_index in sorted(candidates, reverse=True):
        if baseline_index in used_baseline or experiment_index in used_experiment:
            continue
        used_baseline.add(baseline_index)
        used_experiment.add(experiment_index)
    return len(used_baseline)
