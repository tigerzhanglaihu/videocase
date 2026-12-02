"""Find and save the nearest top or bottom chat message bubble."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from utils.chat_frame import read_image, save_image

FindType = Literal["bottom", "top"]


def find_nearest_message_box(
    image_path: str | Path,
    find_type: FindType,
    output_dir: str | Path | None = None,
    *,
    chat_top_ratio: float = 0.12,
    chat_bottom_ratio: float = 0.88,
    min_width: int = 35,
    min_height: int = 18,
    min_area: int = 300,
    padding_y: int = 5,
) -> dict[str, Any] | None:
    """Detect the closest visible bubble and save its full-width crop.

    ``bottom`` selects the lowest visible bubble; ``top`` selects the highest.
    The saved crop is named ``box_<find_type>_<original filename>``. Bounding
    boxes use ``(x1, y1, x2, y2)`` coordinates with exclusive right/bottom edges.
    ``padding_y`` expands the saved crop vertically so bubble borders are kept.
    """
    source = Path(image_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"图片不存在：{source}")
    if find_type not in {"bottom", "top"}:
        raise ValueError("find_type 只能是 'bottom' 或 'top'")
    if not 0 <= chat_top_ratio < chat_bottom_ratio <= 1:
        raise ValueError("chat_top_ratio/chat_bottom_ratio 配置无效")
    if min_width < 1 or min_height < 1 or min_area < 1:
        raise ValueError("消息框最小宽度、高度和面积必须为正数")
    if padding_y < 0:
        raise ValueError("padding_y 不能为负数")

    image = read_image(source)
    result = find_nearest_message_box_in_image(
        image,
        find_type,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        padding_y=padding_y,
    )
    if result is None:
        return None

    output = Path(output_dir).expanduser().resolve() if output_dir is not None else source.parent
    output.mkdir(parents=True, exist_ok=True)
    output_path = output / f"box_{find_type}_{source.name}"
    save_image(result.pop("anchor_image"), output_path)
    result["image_path"] = output_path
    return result


def find_nearest_message_box_in_image(
    image: np.ndarray,
    find_type: FindType,
    *,
    chat_top_ratio: float = 0.12,
    chat_bottom_ratio: float = 0.88,
    min_width: int = 35,
    min_height: int = 18,
    min_area: int = 300,
    padding_y: int = 5,
) -> dict[str, Any] | None:
    """Detect the nearest bubble in a decoded image and return its crop in memory."""
    if find_type not in {"bottom", "top"}:
        raise ValueError("find_type 只能是 'bottom' 或 'top'")
    if not 0 <= chat_top_ratio < chat_bottom_ratio <= 1:
        raise ValueError("chat_top_ratio/chat_bottom_ratio 配置无效")
    if min_width < 1 or min_height < 1 or min_area < 1:
        raise ValueError("消息框最小宽度、高度和面积必须为正数")
    if padding_y < 0:
        raise ValueError("padding_y 不能为负数")

    detection = _detect_message_box(
        image,
        find_type,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
    )
    if detection is None:
        return None

    _, y1, _, y2 = detection["box"]
    crop_y1 = max(0, y1 - padding_y)
    crop_y2 = min(image.shape[0], y2 + padding_y)
    detection["box"] = (0, crop_y1, image.shape[1], crop_y2)
    detection["anchor_image"] = image[crop_y1:crop_y2, :, :].copy()
    return detection


def find_nearest_message_boxes_in_image(
    image: np.ndarray,
    *,
    chat_top_ratio: float = 0.12,
    chat_bottom_ratio: float = 0.88,
    min_width: int = 35,
    min_height: int = 18,
    min_area: int = 300,
    padding_y: int = 5,
) -> dict[FindType, dict[str, Any] | None]:
    """Find both edge bubbles from one segmentation pass on a decoded image."""
    if not 0 <= chat_top_ratio < chat_bottom_ratio <= 1:
        raise ValueError("chat_top_ratio/chat_bottom_ratio 配置无效")
    if min_width < 1 or min_height < 1 or min_area < 1:
        raise ValueError("消息框最小宽度、高度和面积必须为正数")
    if padding_y < 0:
        raise ValueError("padding_y 不能为负数")

    detections = _detect_message_boxes(
        image,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
    )
    result: dict[FindType, dict[str, Any] | None] = {"bottom": None, "top": None}
    for find_type, detection in detections.items():
        if detection is None:
            continue
        crop_y1 = max(0, detection["box"][1] - padding_y)
        crop_y2 = min(image.shape[0], detection["box"][3] + padding_y)
        detection["box"] = (0, crop_y1, image.shape[1], crop_y2)
        detection["anchor_image"] = image[crop_y1:crop_y2, :, :].copy()
        result[find_type] = detection
    return result


def find_message_boxes_in_image(
    image: np.ndarray,
    *,
    chat_top_ratio: float = 0.12,
    chat_bottom_ratio: float = 0.88,
    min_width: int = 35,
    min_height: int = 18,
    min_area: int = 300,
    padding_y: int = 5,
) -> list[dict[str, Any]]:
    """Find all visible message bubbles and return padded full-width crop boxes."""
    if not 0 <= chat_top_ratio < chat_bottom_ratio <= 1:
        raise ValueError("chat_top_ratio/chat_bottom_ratio 配置无效")
    if min_width < 1 or min_height < 1 or min_area < 1:
        raise ValueError("消息框最小宽度、高度和面积必须为正数")
    if padding_y < 0:
        raise ValueError("padding_y 不能为负数")

    height, width = image.shape[:2]
    detections = _detect_message_box_candidates(
        image,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        allow_bottom_clipped=True,
    )
    for detection in detections:
        _, y1, _, y2 = detection["box"]
        crop_y1 = max(0, y1 - padding_y)
        crop_y2 = min(height, y2 + padding_y)
        detection["box"] = (0, crop_y1, width, crop_y2)
    return detections


def _detect_message_box(
    image: np.ndarray,
    find_type: FindType,
    *,
    chat_top_ratio: float,
    chat_bottom_ratio: float,
    min_width: int,
    min_height: int,
    min_area: int,
) -> dict[str, Any] | None:
    return _detect_message_boxes(
        image,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
    )[find_type]


def _detect_message_boxes(
    image: np.ndarray,
    *,
    chat_top_ratio: float,
    chat_bottom_ratio: float,
    min_width: int,
    min_height: int,
    min_area: int,
) -> dict[FindType, dict[str, Any] | None]:
    candidates = _detect_message_box_candidates(
        image,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        allow_bottom_clipped=False,
    )
    if not candidates:
        return {"bottom": None, "top": None}

    targets = {
        "bottom": max(candidates, key=lambda item: (item["box"][3], item["area"])),
        "top": min(candidates, key=lambda item: (item["box"][1], -item["area"])),
    }
    return {
        find_type: {
            key: target[key] for key in ("box", "message_box", "color")
        }
        for find_type, target in targets.items()
    }


def _detect_message_box_candidates(
    image: np.ndarray,
    *,
    chat_top_ratio: float,
    chat_bottom_ratio: float,
    min_width: int,
    min_height: int,
    min_area: int,
    allow_bottom_clipped: bool,
) -> list[dict[str, Any]]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(
        hsv,
        np.array([35, 65, 100], dtype=np.uint8),
        np.array([90, 255, 255], dtype=np.uint8),
    )
    white_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 242], dtype=np.uint8),
        np.array([180, 55, 255], dtype=np.uint8),
    )
    orange_mask = cv2.inRange(
        hsv,
        np.array([5, 35, 150], dtype=np.uint8),
        np.array([30, 255, 255], dtype=np.uint8),
    )

    top = int(height * chat_top_ratio)
    bottom = int(height * chat_bottom_ratio)
    candidates: list[dict[str, Any]] = []
    for color_name, source_mask in (
        ("green", green_mask),
        ("white", white_mask),
        ("orange", orange_mask),
    ):
        mask = source_mask.copy()
        mask[:top, :] = 0
        mask[bottom:, :] = 0
        if color_name == "white":
            mask[:, :int(width * 0.16)] = 0
            mask[:, int(width * 0.82):] = 0

        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for index in range(1, count):
            x, y, box_width, box_height, area = map(int, stats[index])
            y2 = y + box_height
            if box_width < min_width or box_height < min_height or area < min_area:
                continue
            # Keep lower-edge candidates for full-width crops, whose padding
            # can restore a few pixels removed by the viewport boundary.
            if y <= top + 1 or (not allow_bottom_clipped and y2 >= bottom - 1):
                continue
            candidates.append({
                "box": (0, y, width, y2),
                "message_box": (x, y, x + box_width, y2),
                "color": color_name,
                "area": area,
            })

    return candidates


if __name__ == "__main__":
    result = find_nearest_message_box(
        r"F:\video_ocr\artifacts\testrev\frame_00000096_000003.445s.jpg",
        "bottom",
    )
    print(result)
    result = find_nearest_message_box(
        r"F:\video_ocr\artifacts\testrev\frame_00000096_000003.445s.jpg",
        "top",
    )
    print(result)
    result = find_nearest_message_box(
        r"F:\video_ocr\artifacts\testrev\frame_00000102_000003.661s.jpg",
        "bottom",
    )
    print(result)
    result = find_nearest_message_box(
        r"F:\video_ocr\artifacts\testrev\frame_00000102_000003.661s.jpg",
        "top",
    )
    print(result)
