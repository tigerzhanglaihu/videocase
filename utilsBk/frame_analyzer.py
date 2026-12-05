"""Streaming visual pre-analysis for sampled video frames."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from utils.frame_matcher import estimate_frame_match


def analyze_frames(frames: Iterable[tuple[int, float, np.ndarray]]) -> list[dict[str, Any]]:
    """Summarize adjacent sampled-frame changes while retaining one image in memory."""
    summaries: list[dict[str, Any]] = []
    previous: tuple[int, float, np.ndarray] | None = None
    for frame_index, timestamp, frame in frames:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError(f"Sampled frame {frame_index} is empty.")
        height, width = frame.shape[:2]
        summary: dict[str, Any] = {
            "frame_index": int(frame_index),
            "timestamp": float(timestamp),
            "width": int(width),
            "height": int(height),
            "transition": None,
        }
        if previous is not None:
            previous_index, _, previous_frame = previous
            if frame_index <= previous_index:
                raise ValueError("Sampled frames must be supplied in increasing frame order.")
            summary["transition"] = {
                "from_frame": int(previous_index),
                **estimate_frame_match(previous_frame, frame),
            }
        summaries.append(summary)
        previous = (int(frame_index), float(timestamp), frame)
    return summaries
