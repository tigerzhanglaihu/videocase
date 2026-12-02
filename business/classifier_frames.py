"""Sample 40%/50%/60% frames, persist them per run, and classify the video."""

from __future__ import annotations

import cv2
from loguru import logger
from pathlib import Path
from typing import Any

from utils.chat_recognition import evaluate_chat_frame
from utils.classifier import Classification
from utils.run_artifacts import KeyframeRunLog

RATIOS = (0.4, 0.5, 0.6)


# 从视频 40%/50%/60% 位置提取分类帧，返回分类结论、帧数据与逐帧观测
def extract_classifier_frames(
    path: Path,
    video: dict[str, Any],
    run_log: KeyframeRunLog | None = None,
) -> tuple[Classification, list[tuple[int, float, Any]], dict[int, dict[str, Any]]]:
    """在视频 40%/50%/60% 位置取帧，判定是否为聊天内容。

    每帧通过 ``run_log`` 写入本次 run 的独立目录（同帧索引自动去重，
    由 ``finish()`` 汇总进 manifest）；任意一帧被判定为聊天时立即结束循环。

    Returns:
        ``(classification, frames, observations)``：``frames`` 为
        ``(frame_index, timestamp, image)`` 列表，``observations`` 以
        ``frame_index`` 为 key，结构固定，可直接交给对话重建流程。
    """
    fps = float(video.get("fps") or 0)
    total_frames = int(video.get("frame_count") or 0)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video for classifier frames: {path}")
    try:
        if fps <= 0:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        if total_frames <= 0:
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or total_frames <= 0:
            raise ValueError("Video metadata does not contain a usable frame rate and frame count.")
        logger.info("Extracting classifier frames: video={} fps={:.2f} total_frames={}",
                    path, fps, total_frames)

        frames: list[tuple[int, float, Any]] = []
        observations: dict[int, dict[str, Any]] = {}
        frame_verdicts: list[str] = []
        for ratio in RATIOS:
            frame_index = min(total_frames - 1, max(0, round((total_frames - 1) * ratio)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, image = capture.read()
            if not ok or image is None or image.size == 0:
                raise ValueError(f"Failed to decode classifier frame at index {frame_index}")

            timestamp = frame_index / fps
            if run_log is not None:
                run_log.save_frame("classifier", frame_index, timestamp, image)

            frames.append((frame_index, timestamp, image))
            evaluation = evaluate_chat_frame(image, frame_index, timestamp)
            frame_verdicts.append(evaluation["verdict"])
            observation = evaluation["observation"]
            observations[frame_index] = observation

            if evaluation["verdict"] == "CHAT":
                confidence = max((float(message.get("confidence") or 0.0)
                                  for message in observation.get("messages", [])), default=0.0)
                logger.info("Chat frame detected at {:.0%} with score {:.2f}; stop classifier frame extraction",
                            ratio, evaluation["score"])
                return (
                    Classification("CHAT", "GENERIC", confidence,
                                   f"Chat content detected at {ratio:.0%} with score "
                                   f"{evaluation['score']:.2f}; reasons: "
                                   f"{', '.join(evaluation['reasons']) or 'chat evidence'}.", "chat_ocr"),
                    frames,
                    observations,
                )

        if frame_verdicts and all(verdict == "NON_CHAT" for verdict in frame_verdicts):
            classification = Classification(
                "NON_CHAT", "UNKNOWN", 0.0,
                "All sampled frames were rejected by chat visual and OCR evidence.", "chat_ocr",
            )
        else:
            classification = Classification(
                "UNKNOWN", "UNKNOWN", 0.0,
                "No sampled frame reached the chat confidence threshold.", "chat_ocr",
            )
        logger.info("No chat content in classifier frames: indices={} verdicts={}",
                    sorted(observations), frame_verdicts)
        return (
            classification,
            frames,
            observations,
        )
    finally:
        capture.release()
