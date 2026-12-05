
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from utils.chat_recognition import observe_chat_frame_visual



def is_chat_observation(
    observation: dict,
    image_shape: tuple[int, ...],
    *,
    source: str = "<frame>",
) -> bool:
    """Classify a chat frame from visual metadata only; never inspect OCR text."""

    height, width = image_shape[:2]
    if height <= 0 or width <= 0:
        return False

    features = observation.get("visual_features")
    if not isinstance(features, dict):
        # Legacy observations contain no visual metadata and cannot be
        # classified without image pixels. Fail closed rather than infer from OCR.
        return False
    if features.get("is_chat_frame") is not None:
        return bool(features["is_chat_frame"])
    try:
        bubble_count = int(features.get("bubble_count", 0))
        left_count = int(features.get("left_bubble_count", 0))
        right_count = int(features.get("right_bubble_count", 0))
        score = float(features.get("chat_score", observation.get("chat_score", 0.0)))
    except (TypeError, ValueError):
        return False
    return (left_count > 0 and right_count > 0) or (bubble_count >= 2 and score >= 0.55)

def is_chat_frame(image_path: str | Path) -> bool:
    """Detect whether an image is a chat screenshot."""

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    buffer = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Unable to decode image: {path}")

    observation = observe_chat_frame_visual(image, 0, 0.0)
    return is_chat_observation(observation, image.shape, source=str(path))
