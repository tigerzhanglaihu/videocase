
from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np
from loguru import logger

from utils.chat_recognition import recognize_chat_frame



def is_chat_observation(
    observation: dict,
    image_shape: tuple[int, ...],
    *,
    source: str = "<frame>",
) -> bool:
    """Reject UI panels that happen to contain several OCR-readable boxes."""

    height, width = image_shape[:2]
    if height <= 0 or width <= 0:
        return False

    messages = observation.get("messages", [])

    candidates = []
    has_not_playing = False
    has_no_home_setup = False

    for message in messages:
        if message.get("speaker_role") == "system":
            continue

        raw_text = str(message.get("text", "")).strip()
        if not raw_text:
            continue

        normalized = re.sub(r"[^a-z0-9]", "", raw_text.casefold())

        if normalized == "notplaying":
            has_not_playing = True
        elif normalized == "nohomesetup":
            has_no_home_setup = True

        box = message.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue

        try:
            x, y, box_width, box_height = map(float, box)
        except (TypeError, ValueError):
            continue

        if (
            box_width <= 0
            or box_height <= 0
            or box_height > height * 0.16
            or box_width > width * 0.90
        ):
            continue

        text = re.sub(r"\s+", "", raw_text)

        candidates.append((
            y + box_height / 2.0,
            y,
            y + box_height,
            text,
        ))

    if len(candidates) < 3:
        return False

    if has_not_playing and has_no_home_setup:
        return False

    candidates.sort(key=lambda item: item[0])

    # Each row maintains its vertical overlap boundaries.
    # [center_sum, count, min_bottom, max_top, meaningful]
    rows = []

    for center_y, top, bottom, text in candidates:
        matching_row = None

        for row in reversed(rows):
            if row[2] > top and row[3] < bottom:
                matching_row = row
                break

        if matching_row is None:
            rows.append([
                center_y,
                1,
                bottom,
                top,
                len(text) >= 3,
            ])
        else:
            matching_row[0] += center_y
            matching_row[1] += 1
            matching_row[2] = min(matching_row[2], bottom)
            matching_row[3] = max(matching_row[3], top)
            matching_row[4] = matching_row[4] or len(text) >= 3

    row_count = len(rows)

    if row_count < 3:
        return False

    meaningful_rows = sum(row[4] for row in rows)
    grid_rows = sum(row[1] > 1 for row in rows)

    row_centers = [
        row[0] / row[1]
        for row in rows
    ]

    spread = max(row_centers) - min(row_centers)

    result = (
        meaningful_rows >= 2
        and grid_rows <= 1
        and spread >= height * 0.12
    )

    logger.info(
        "Chat frame check: path={} messages={} rows={} spread={} result={}",
        source,
        len(candidates),
        row_count,
        round(spread, 1),
        result,
    )

    return result

def is_chat_frame(image_path: str | Path) -> bool:
    """Detect whether an image is a chat screenshot."""

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    buffer = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Unable to decode image: {path}")

    observation = recognize_chat_frame(image, 0, 0.0)
    return is_chat_observation(observation, image.shape, source=str(path))
