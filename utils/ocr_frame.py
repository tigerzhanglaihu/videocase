
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from utils.chat_frame import read_image
from utils.chat_recognition import observe_chat_frame_visual
from utils.ocr_long_chat import parse_chat_content
from utils.updown_check import calculate_chat_ui_bounds, content_bounds


def ocr_frame(
    image_path: str | Path,
    *,
    top_margin_ratio: float | None = None,
    bottom_margin_ratio: float | None = None,
    crop_bounds: dict[str, int | float] | None = None,
    platform: str = "GENERIC",
    recipient: str | None = None,
    reference_date: date | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    """识别完整截图或已裁正文，消息和时间分隔符均返回原帧坐标。

    传入 crop_bounds 时，输入已裁剪，禁止从正文推断标题或重复应用边距。
    """
    original = read_image(image_path)
    height = original.shape[0]
    recipient = (recipient or "").strip() or None
    if crop_bounds is not None:
        if top_margin_ratio is not None or bottom_margin_ratio is not None:
            raise ValueError("已裁剪正文不能再指定裁剪边距")
        height = int(crop_bounds["height"])
        top_y, bottom_y = int(crop_bounds["top_y"]), int(crop_bounds["bottom_y"])
        if not (0 <= top_y < bottom_y <= height) or original.shape[:2] != (
            bottom_y - top_y, int(crop_bounds["width"])
        ):
            raise ValueError("正文图片尺寸与原帧裁剪范围不一致")
        top_margin_ratio = crop_bounds["top_ratio"]
        bottom_margin_ratio = crop_bounds["bottom_ratio"]
        content = original
    else:
        if top_margin_ratio is None or bottom_margin_ratio is None or recipient is None:
            bounds = calculate_chat_ui_bounds(
                original, with_recipient=recipient is None, debug=debug,
            )
            if top_margin_ratio is None:
                top_margin_ratio = bounds["top_ratio"]
            if bottom_margin_ratio is None:
                bottom_margin_ratio = bounds["bottom_ratio"]
            if recipient is None:
                recipient = bounds.get("recipient")
        top_y, bottom_y = content_bounds(height, top_margin_ratio, bottom_margin_ratio)
        content = original[top_y:bottom_y, :]
    record = parse_chat_content(
        content, file_name=Path(image_path).name,
        mode="frame", recipient=recipient,
        platform=platform, reference_date=reference_date, debug=debug,
    )
    record["source"].update({
        "height": height,
        "content_region": {
            "top_y": top_y, "bottom_y": bottom_y,
            "top_margin_ratio": top_margin_ratio,
            "bottom_margin_ratio": bottom_margin_ratio,
        },
    })
    for item in record["time_separators"] + record["messages"]:
        item["position"][1] += top_y
    return record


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


if __name__ == "__main__":
    result = ocr_frame(image_path=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261214_234239_413526_2bb5a409\keyframes_forward\frame_61_6.100s.png",
              )
    print(result)
    for c in result["messages"]:
        print(c["sender"],c["timestamp"],c["content"])
