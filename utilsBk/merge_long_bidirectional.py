"""Merge chat screenshots forward, then deduplicate or append missed frames."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

_MAX_JPEG_SIDE = 65_000
_MAX_CANVAS_PIXELS = 250_000_000


def _append_vertical(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    width = top.shape[1]
    output_height = top.shape[0] + bottom.shape[0]
    if max(width, output_height) > _MAX_JPEG_SIDE:
        raise ValueError(f"合并长图尺寸超过 JPEG 限制：{width}x{output_height}")
    if width * output_height > _MAX_CANVAS_PIXELS:
        raise ValueError("合并长图过大，请减少待合并截图数量")
    return np.vstack((top, bottom))


def _match_vertical(
    long_img: np.ndarray,
    patch: np.ndarray,
    threshold: float = 0.88,
    search_top_y: int = 0,
) -> Optional[Tuple[int, float]]:
    """Find a full-width vertical patch in a long image."""
    if long_img.ndim not in (2, 3) or patch.ndim not in (2, 3):
        return None
    if long_img.shape[1] != patch.shape[1] or patch.shape[0] < 1:
        return None

    search_top_y = max(0, min(int(search_top_y), long_img.shape[0]))
    roi = long_img[search_top_y:, :]
    if roi.shape[0] < patch.shape[0]:
        return None

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    if float(np.std(patch_gray)) < 8.0:
        return None

    scores = cv2.matchTemplate(roi_gray, patch_gray, cv2.TM_CCOEFF_NORMED)
    _, max_score, _, max_location = cv2.minMaxLoc(scores)
    if np.isfinite(max_score) and max_score >= threshold:
        return search_top_y + int(max_location[1]), float(max_score)
    return None


def merge_frames_bidirectional(
    frames: list[np.ndarray],
    top_bar_ratio: float = 0.09,
    bottom_bar_ratio: float = 0.08,
    match_threshold: float = 0.88,
) -> tuple[np.ndarray, list[int]]:
    """Forward-merge frames, then deduplicate or append frames missed forward.

    Frames must have matching dimensions and be ordered by video time. Returned
    ``break_ys`` mark append points where no visual overlap could be established.
    """
    if not frames:
        raise ValueError("frames 不能为空")
    if not 0.0 <= top_bar_ratio < 1.0 or not 0.0 <= bottom_bar_ratio < 1.0:
        raise ValueError("顶部和底部裁剪比例必须在 [0, 1) 范围内")
    if top_bar_ratio + bottom_bar_ratio >= 1.0:
        raise ValueError("顶部和底部裁剪比例之和必须小于 1")
    if not 0.0 < match_threshold <= 1.0:
        raise ValueError("match_threshold 必须在 (0, 1] 范围内")

    first_shape = frames[0].shape
    if len(first_shape) != 3 or first_shape[2] != 3:
        raise ValueError("frames 必须是 BGR 彩色图像")
    if any(frame.shape != first_shape for frame in frames):
        raise ValueError("所有待合并截图的尺寸必须一致")

    frame_height, _ = first_shape[:2]
    top_height = int(round(frame_height * top_bar_ratio))
    bottom_height = int(round(frame_height * bottom_bar_ratio))
    if frame_height - bottom_height <= top_height:
        raise ValueError("裁剪固定栏后没有可合并的正文区域")

    long_img = frames[0][:frame_height - bottom_height, :].copy()
    unmerged_frames: list[np.ndarray] = []

    def extract_body(frame: np.ndarray) -> np.ndarray:
        return frame[top_height:frame.shape[0] - bottom_height, :]

    for frame in frames[1:]:
        body = extract_body(frame)
        body_height = body.shape[0]
        strip_height = max(40, int(body_height * 0.35))
        top_strip = body[:min(strip_height, body_height), :]
        search_start = max(0, long_img.shape[0] - int(frame_height * 1.5))
        hit = _match_vertical(
            long_img, top_strip, match_threshold, search_top_y=search_start,
        )
        if hit is None:
            unmerged_frames.append(frame)
            continue

        match_y, _ = hit
        overlap_height = long_img.shape[0] - match_y
        if 0 < overlap_height < body_height:
            long_img = _append_vertical(long_img, body[overlap_height:, :])

    break_ys: list[int] = []
    for frame in unmerged_frames:
        body = extract_body(frame)
        body_height = body.shape[0]
        core_top = int(body_height * 0.10)
        core_bottom = max(core_top + 1, int(body_height * 0.90))
        core = body[core_top:core_bottom, :]
        core_gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
        if float(np.std(core_gray)) < 8.0:
            continue
        if _match_vertical(long_img, core, match_threshold) is not None:
            continue

        strip_height = max(40, int(body_height * 0.40))
        top_strip = body[:min(strip_height, body_height), :]
        tail_start = max(0, long_img.shape[0] - body_height)
        partial_hit = _match_vertical(
            long_img, top_strip, match_threshold, search_top_y=tail_start,
        )
        if partial_hit is not None:
            match_y, _ = partial_hit
            overlap_height = long_img.shape[0] - match_y
            if 0 < overlap_height < body_height:
                long_img = _append_vertical(long_img, body[overlap_height:, :])
            continue

        break_ys.append(int(long_img.shape[0]))
        long_img = _append_vertical(long_img, body)

    return long_img, break_ys
