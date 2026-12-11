"""Business orchestration for baseline and experimental chat-video OCR."""

from __future__ import annotations

import json
import shutil
import yaml
from pathlib import Path
from typing import Any, Literal
from loguru import logger
from utils.run_artifacts import KeyframeRunLog
from utils.video_ffmpeg import extract_coherent_keyframes_ffmpeg
from utils.filter_chat_keyframes import filter_chat_keyframes_bidirectional, is_blurry
from utils.image_dedup import filter_similar_images
from utils.chat_frame import read_image
from utils.chat_recognition import observe_chat_frame_visual
from utils.ocr_frame import is_chat_observation
from utils.merge_long_builder import merge_up_down_chat_images
from utils.ocr_long_chat import parse_chat_paddle27
from utils.frame_sort import frame_file_sort_key


def _generate_chat_frame_artifacts(
    *,
    path: Path,
    platform: str,
    debugflag: bool,
) -> dict[str, Any]:
    """Extract coherent FFmpeg keyframes, filter them, and load the OCR summary."""
    run_log = KeyframeRunLog(path)
    profile_path = Path(__file__).resolve().parents[1] / "config" / "video_profiles.yaml"
    profiles = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    profile = profiles.get(platform.upper(), profiles["GENERIC"])
    sample_fps = float(profile.get("sample_fps") or 0)
    if sample_fps <= 0:
        raise ValueError(f"平台 {platform} 的 sample_fps 必须为正数")
    if debugflag:
        logger.debug("Profile loaded: platform={} sample_fps={}", platform.upper(), sample_fps)

    frames_dir = run_log.stage_dir("frames")

    extraction = extract_coherent_keyframes_ffmpeg(
        video_path=str(path),
        output_dir=str(frames_dir),
        sample_fps=sample_fps,
        debug=debugflag,
    )

    sampled_frame_count = extraction.processed_frames
    if debugflag:
        logger.debug("Video frames extracted: processed={} saved={}",
                     extraction.processed_frames, extraction.saved_keyframes)

    # Reject blur and non-chat screens before adjacent-frame deduplication.
    valid_frames_dir = run_log.stage_dir("valid_frames")
    for index, frame_path in enumerate(sorted(frames_dir.iterdir(), key=frame_file_sort_key)):
        if not frame_path.is_file():
            continue
        try:
            image = read_image(frame_path)
        except ValueError:
            if debugflag:
                logger.debug("Skipping unreadable extracted frame: {}", frame_path.name)
            continue
        if is_blurry(
            image,
            debug=debugflag,
            frame_name=frame_path.name,
        )["is_blurry"]:
            continue
        observation = observe_chat_frame_visual(image, index, 0.0)
        if is_chat_observation(observation, image.shape, source=frame_path.name):
            shutil.copy2(frame_path, valid_frames_dir / frame_path.name)

    # Compare frames in timestamp filename order; images over 95% similar are dropped.
    deduplicated_dir = run_log.stage_dir("deduplicated_frames")
    dedup_summary = filter_similar_images(
        valid_frames_dir,
        deduplicated_dir,
        similarity_threshold=0.95,
        debug=debugflag,
    )
    preprocessed_dir = run_log.stage_dir("preprocessed_frames")
    for frame_path in sorted(deduplicated_dir.iterdir(), key=frame_file_sort_key):
        if not frame_path.is_file():
            continue
        shutil.copy2(frame_path, preprocessed_dir / frame_path.name)

    # Run both directional state machines separately.
    direction_order: tuple[Literal["up", "down"], Literal["up", "down"]] = ("up", "down")
    directional_dirs = {
        "up": run_log.stage_dir("forward_frames"),
        "down": run_log.stage_dir("reverse_frames"),
    }
    directional_paths: dict[str, list[Path]] = {}
    for direction in direction_order:
        directional_paths[direction] = filter_chat_keyframes_bidirectional(
            preprocessed_dir,
            directional_dirs[direction],
            scroll_type=direction,
            match_threshold=0.80,
            search_top_ratio=0.05,
            search_bottom_ratio=0.92,
            top_threshold=0.25,
            movement_tolerance_px=5,
            debug=debugflag,
        )

    keyframes_dir = run_log.stage_dir("keyframes")
    keyframe_paths: list[Path] = []
    for direction in ("up", "down"):
        for frame_path in directional_paths[direction]:
            target = keyframes_dir / frame_path.name
            if not target.exists():
                shutil.copy2(frame_path, target)
                keyframe_paths.append(target)

    # Stitch up/down keyframes and OCR the generated long-image segments.
    long_image_dir = run_log.stage_dir("long_images")
    merged_images: list[str] = []
    messages: list[dict[str, Any]] = []
    if directional_paths["up"] or directional_paths["down"]:
        merge_summary = merge_up_down_chat_images(
            str(directional_dirs["up"]),
            str(directional_dirs["down"]),
            str(long_image_dir),
            debug=debugflag,
        )
        merged_images = merge_summary["merged_images"]
        for merged_image in merged_images:
            ocr_result = parse_chat_paddle27(merged_image, debug=debugflag)
            ocr_messages = ocr_result.get("messages") if isinstance(ocr_result, dict) else None
            if not isinstance(ocr_messages, list):
                raise TypeError("长图 OCR 结果格式无效")
            for message in ocr_messages:
                message["source_file"] = Path(merged_image).name
                messages.append(message)

    preprocessed_count = sum(1 for item in preprocessed_dir.iterdir() if item.is_file())
    summary_path = run_log.stage_dir("summary") / "chat_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "frame_count": preprocessed_count,
                "message_count": len(messages),
                "frames": [],
                "messages": messages,
                "merged_long_images": [Path(item).name for item in merged_images],
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    result = {
        "conversation": messages,
        "observations": [],
        "quality": {
            "sampled_frames": sampled_frame_count,
            "ffmpeg_keyframes": extraction.saved_keyframes,
            "deduplicated_frames": int(dedup_summary["kept"]),
            "preprocessed_chat_frames": preprocessed_count,
            "up_keyframes": len(directional_paths["up"]),
            "down_keyframes": len(directional_paths["down"]),
            "keyframes": len(keyframe_paths),
            "long_images": len(merged_images),
            "ocr_frames": len(merged_images),
            "message_count": len(messages),
        },
    }
    run_log.finish("completed")
    return result

if __name__ == "__main__":
    _generate_chat_frame_artifacts(
        path=Path(r"F:\video_ocr\1a9d9ac108c782ffaaab5ba928e4039f.mp4"),
        platform="GENERIC",
        debugflag=True,
    )
