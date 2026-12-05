"""Video metadata inspection and targeted preflight/analysis frame extraction."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.run_artifacts import KeyframeRunLog


def inspect_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Unable to open video; verify that the file is a supported MP4 or MOV.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    if fps <= 0 or frame_count <= 0:
        raise ValueError("Video metadata does not contain a usable frame rate and frame count.")
    return {"path": str(path), "duration_seconds": frame_count / fps, "width": width,
            "height": height, "fps": fps, "frame_count": frame_count}


def _is_valid_frame(frame: Any) -> bool:
    return frame is not None and frame.size > 0 and float(
        np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    ) >= 3.0


def extract_classifier_frames(path: Path, video: dict[str, Any],
                              run_log: KeyframeRunLog | None = None
                              ) -> list[tuple[int, float, Any]]:
    """Seek to 40/50/60 percent and return up to three decodable non-black frames.

    When ``run_log`` is provided, each selected frame is also written to the
    run's artifacts directory under ``frames/`` with the ``classifier`` category.
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Unable to reopen video for classifier frame extraction.")
    fps = float(video["fps"])
    count = int(video["frame_count"])
    frames: list[tuple[int, float, Any]] = []
    used_indices: set[int] = set()
    try:
        for ratio in (0.4, 0.5, 0.6):
            target = min(count - 1, max(0, round((count - 1) * ratio)))
            if target in used_indices:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, target)
            selected = None
            selected_index = target
            # Search a small neighborhood so a transition/black frame cannot hide
            # nearby content. Prefer the target and then move forward before back.
            offsets = [0, *[n for step in range(1, max(2, round(fps)) + 1) for n in (step, -step)]]
            for offset in offsets:
                candidate_index = target + offset
                if candidate_index < 0 or candidate_index >= count or candidate_index in used_indices:
                    continue
                capture.set(cv2.CAP_PROP_POS_FRAMES, candidate_index)
                ok, candidate = capture.read()
                if ok and _is_valid_frame(candidate):
                    selected, selected_index = candidate, candidate_index
                    break
            if selected is not None:
                used_indices.add(selected_index)
                timestamp = selected_index / fps
                if run_log is not None:
                    run_log.save_frame("classifier", selected_index, timestamp, selected)
                frames.append((selected_index, timestamp, selected))
    finally:
        capture.release()
    if not frames:
        raise ValueError("No decodable non-black frame was found near the video midpoint.")
    return frames


def iter_sampled_frames(path: Path, video: dict[str, Any], sample_fps: float,
                        cached_frames: dict[int, Any] | None = None) -> Iterator[tuple[int, float, Any]]:
    """Yield configured analysis samples plus preflight frames, without duplicate indices."""
    fps = float(video["fps"])
    stride = max(1, round(fps / sample_fps)) if sample_fps > 0 else 1
    cached = cached_frames or {}
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Unable to reopen video for CHAT analysis sampling.")
    index = 0
    try:
        while True:
            if index in cached:
                if not capture.grab():
                    break
                yield index, index / fps, cached[index]
            elif index % stride == 0:
                ok, frame = capture.read()
                if not ok:
                    break
                yield index, index / fps, frame
                index += 1
                continue
            else:
                ok = capture.grab()
                if not ok:
                    break
            index += 1
    finally:
        capture.release()
