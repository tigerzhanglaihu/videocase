"""Business orchestration for baseline and experimental chat-video OCR."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from business.chat_frame_filter import filter_chat_keyframes_bidirectional
from business.classifier_frames import extract_classifier_frames
from business.chat_summary import chat_know_main
from utils.align import align_chat_observations
from utils.chat_frame import read_image, save_image
from utils.chat_recognition import recognize_chat_frame
from utils.classifier import Classification
from utils.config import CHAT_IMAGE_MERGE_CONFIG, load_profile
from utils.extractor import inspect_video, iter_sampled_frames
from utils.frame_analyzer import analyze_frames
from utils.keyframe_selector import choose_supplement_frames, select_keyframes
from utils.conversation_reconstructor import reconstruct_with_details
from utils.long_image_merger import merge_long_images
from utils.merge_long_bidirectional import merge_frames_bidirectional
from utils.run_artifacts import KeyframeRunLog
from utils.video_ffmpeg import extract_coherent_keyframes_ffmpeg

_PLATFORMS = {"WECHAT", "QQ", "TELEGRAM", "GENERIC"}


def process_video(
    input_path: str | Path,
    platform: str | None = None,
    debugflag: bool = False,
    keyframe_experiment: bool = False,
    compare_keyframes: bool = False,
) -> dict[str, Any]:
    """Classify a video, select chat keyframes, and return the OCR summary."""
    path = Path(input_path)
    _validate_input(path)
    run_log = KeyframeRunLog(path)
    classification: Classification | None = None
    try:
        video = inspect_video(path)
        classification, classifier_frames, _preflight_observations = extract_classifier_frames(
            path, video, run_log
        )
        if classification.type == "CHAT" and platform:
            selected_platform = platform.upper()
            if selected_platform not in _PLATFORMS:
                raise ValueError(f"Unsupported chat platform: {selected_platform}")
            classification = replace(classification, platform=selected_platform)
        result = _new_result(path, video, classification, len(classifier_frames))

        if classification.type == "CHAT":
            chat_result = _generate_chat_frame_artifacts(
                path=path,
                platform=classification.platform,
                run_log=run_log,
                debugflag=debugflag,
            )
            _apply_chat_result(result, chat_result, classification.platform)
        else:
            result["processing"] = {
                "status": "SKIPPED",
                "reason": f"No CHAT extraction is configured for {classification.type}.",
            }

        run_log.finish("completed", classification.to_dict())
        return result
    except Exception as exc:
        run_log.finish("failed", classification.to_dict() if classification else None,
                       error_type=type(exc).__name__)
        raise

def _generate_chat_frame_artifacts(
    *,
    path: Path,
    platform: str,
    run_log: KeyframeRunLog,
    debugflag: bool,
) -> dict[str, Any]:
    """Extract coherent FFmpeg keyframes, filter them, and load the OCR summary."""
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
    keyframes_dir = run_log.stage_dir("keyframes")
    keyframe_paths = filter_chat_keyframes_bidirectional(
        frames_dir,
        keyframes_dir,
        scroll_type="all",
        debug=debugflag,
    )
    long_image_summary = None
    bidirectional_image_path: Path | None = None
    break_ys: list[int] = []
    if keyframe_paths and CHAT_IMAGE_MERGE_CONFIG.get("enabled", True):
        long_image_dir = run_log.stage_dir("long_images")
        long_image_summary = merge_long_images(
            image_dir=keyframes_dir,
            direction="down",
            debug_flag=debugflag,
            output_dir=long_image_dir,
        )
        keyframe_images = [read_image(frame_path) for frame_path in keyframe_paths]
        merged_image, break_ys = merge_frames_bidirectional(keyframe_images)
        bidirectional_image_path = long_image_dir / "merged_long_bidirectional.jpg"
        save_image(merged_image, bidirectional_image_path)
    summary_path = chat_know_main(
        keyframes_dir,
        output_json=run_log.stage_dir("summary") / "chat_summary.json",
        debugflag=debugflag,
        merged_image_path=bidirectional_image_path,
        break_ys=break_ys,
    )
    with summary_path.open("r", encoding="utf-8") as summary_file:
        summary = json.load(summary_file)
    if (
        not isinstance(summary, dict)
        or not isinstance(summary.get("frames"), list)
        or not isinstance(summary.get("messages"), list)
    ):
        raise TypeError("聊天 OCR 汇总 JSON 格式无效")

    frame_records = summary["frames"]
    messages = summary["messages"]
    return {
        "conversation": messages,
        "observations": frame_records,
        "quality": {
            "sampled_frames": sampled_frame_count,
            "ffmpeg_keyframes": extraction.saved_keyframes,
            "ocr_frames": len(frame_records),
            "keyframes": len(keyframe_paths),
            "long_image_frames": (
                long_image_summary["frame_count"] if long_image_summary else 0
            ),
            "long_image_breaks": len(break_ys),
            "message_count": len(messages),
        },
    }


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
