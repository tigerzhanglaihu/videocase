"""Conservative visual matching used only to prioritize OCR frames."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _content_gray(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("Frame must be a non-empty grayscale or color image.")
    height, width = image.shape[:2]
    top, bottom = int(height * 0.10), int(height * 0.90)
    left, right = int(width * 0.08), int(width * 0.92)
    content = image[top:bottom, left:right]
    if content.size == 0:
        raise ValueError("Frame is too small for content-region analysis.")
    gray = content if content.ndim == 2 else cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
    target_width = 320
    target_height = max(64, round(gray.shape[0] * target_width / gray.shape[1]))
    return cv2.resize(gray, (target_width, target_height), interpolation=cv2.INTER_AREA)


def estimate_frame_match(previous: np.ndarray, current: np.ndarray) -> dict[str, Any]:
    """Estimate image-space vertical motion without assigning OCR coordinates.

    A low-confidence result is deliberately unresolved. The keyframe selector
    uses that signal to retain more OCR frames rather than guessing movement.
    """
    old_gray = _content_gray(previous)
    new_gray = _content_gray(current)
    if old_gray.shape != new_gray.shape:
        return {
            "resolved": False,
            "displacement_y": None,
            "direction": "unknown",
            "confidence": 0.0,
            "change_ratio": 1.0,
            "duplicate": False,
        }

    delta = cv2.absdiff(old_gray, new_gray)
    change_ratio = float(np.mean(delta) / 255.0)
    if change_ratio <= 0.002:
        return {
            "resolved": True,
            "displacement_y": 0.0,
            "direction": "stationary",
            "confidence": 1.0,
            "change_ratio": change_ratio,
            "duplicate": True,
        }

    old_float = old_gray.astype(np.float32)
    new_float = new_gray.astype(np.float32)
    window = cv2.createHanningWindow((old_gray.shape[1], old_gray.shape[0]), cv2.CV_32F)
    (shift_x, shift_y), response = cv2.phaseCorrelate(old_float, new_float, window)
    confidence = max(0.0, min(1.0, float(response)))
    content_height = old_gray.shape[0]
    resolved = (
        confidence >= 0.08
        and abs(shift_x) <= old_gray.shape[1] * 0.10
        and abs(shift_y) <= content_height * 0.80
    )
    displacement = float(shift_y) if resolved else None
    direction = (
        "unknown" if not resolved else
        "stationary" if abs(shift_y) < 2.0 else
        "content_up" if shift_y < 0 else "content_down"
    )
    return {
        "resolved": resolved,
        "displacement_y": displacement,
        "direction": direction,
        "confidence": confidence,
        "change_ratio": change_ratio,
        "duplicate": False,
    }
