
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


def _load_image(image: str | Path | np.ndarray) -> np.ndarray:
    """Load image or validate an existing BGR image."""
    if isinstance(image, (str, Path)):
        result = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if result is None:
            raise ValueError(f"Cannot read image: {image}")
        return result

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid image")

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    return image.copy()


def _normalize_width(
    main_image: np.ndarray,
    secondary_image: np.ndarray,
    bubble_boxes: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Normalize screenshot width to main-image width."""
    main_h, main_w = main_image.shape[:2]
    sec_h, sec_w = secondary_image.shape[:2]

    if sec_w != main_w:
        scale = main_w / sec_w
        new_h = max(1, round(sec_h * scale))
        secondary_image = cv2.resize(
            secondary_image,
            (main_w, new_h),
            interpolation=cv2.INTER_AREA,
        )

        boxes = [
            (
                0,
                round(int(b[1]) * scale),
                main_w,
                max(1, round(int(b[3]) * scale)),
            )
            for b in bubble_boxes
        ]
    else:
        boxes = [
            (0, int(b[1]), main_w, int(b[3]))
            for b in bubble_boxes
        ]

    valid = []
    for x, y, w, h in boxes:
        y1 = max(0, y)
        y2 = min(secondary_image.shape[0], y + h)
        if y2 > y1:
            valid.append((0, y1, main_w, y2 - y1))

    return main_image, secondary_image, valid


def _prepare_gray(image: np.ndarray) -> np.ndarray:
    """Prepare image for OpenCV matching."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Slight blur reduces compression and antialiasing noise.
    return cv2.GaussianBlur(gray, (3, 3), 0)


def _find_template(
    main_gray: np.ndarray,
    template: np.ndarray,
) -> dict[str, Any] | None:
    """Find the best vertical position of a full-width template."""
    main_h, main_w = main_gray.shape
    template_h, template_w = template.shape

    if template_w != main_w or template_h > main_h:
        return None

    result = cv2.matchTemplate(
        main_gray,
        template,
        cv2.TM_CCOEFF_NORMED,
    )

    _, max_score, _, max_location = cv2.minMaxLoc(result)

    return {
        "y": int(max_location[1]),
        "score": float(max_score),
        "height": int(template_h),
        "width": int(template_w),
    }


def _select_edge_bubbles(
    bubble_boxes: Sequence[Sequence[int]],
    scroll_type: str,
    max_bubbles: int,
) -> list[tuple[int, int, int, int]]:
    """Select consecutive bubbles from the scrolling edge."""
    boxes = sorted(
        [
            (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            for b in bubble_boxes
            if len(b) >= 4 and int(b[3]) > 0
        ],
        key=lambda b: b[1],
    )

    if scroll_type == "down":
        return boxes[-max_bubbles:]

    if scroll_type == "up":
        return boxes[:max_bubbles]

    raise ValueError("scroll_type must be 'down' or 'up'")


def debug_match_bubble_regions(
    main_image: str | Path | np.ndarray,
    secondary_image: str | Path | np.ndarray,
    scroll_type: str,
    bubble_boxes: Sequence[Sequence[int]],
    debug_dir: str | Path = "debug/bubble_match",
    max_bubbles: int = 3,
    min_match_score: float = 0.78,
    max_offset_deviation: float = 8.0,
) -> dict[str, Any]:
    """
    Match full-screen-width bubble-height strips.

    Args:
        main_image:
            Already merged main image.
        secondary_image:
            One secondary screenshot.
        scroll_type:
            'down' or 'up'.
        bubble_boxes:
            Bubble bounding boxes in secondary screenshot.
            Format: [(x, y, width, height), ...].
        debug_dir:
            Debug output directory.
        max_bubbles:
            Number of edge bubbles used as anchors.
        min_match_score:
            Minimum OpenCV matching score.
        max_offset_deviation:
            Maximum allowed deviation from median offset.

    Returns:
        Matching positions, offsets, scores and debug image paths.
    """
    main = _load_image(main_image)
    secondary = _load_image(secondary_image)

    main, secondary, normalized_boxes = _normalize_width(
        main,
        secondary,
        bubble_boxes,
    )

    selected_boxes = _select_edge_bubbles(
        normalized_boxes,
        scroll_type,
        max_bubbles,
    )

    if not selected_boxes:
        raise ValueError("No valid bubble boxes found")

    main_gray = _prepare_gray(main)
    secondary_gray = _prepare_gray(secondary)

    matches = []

    for index, (_, y, w, h) in enumerate(selected_boxes):
        # Full screen width, exact bubble height.
        template = secondary_gray[y:y + h, 0:w]

        if template.size == 0 or template.shape[0] < 5:
            continue

        match = _find_template(main_gray, template)

        if match is None:
            continue

        offset = match["y"] - y

        matches.append({
            "index": index,
            "secondary_y": y,
            "main_y": match["y"],
            "height": h,
            "offset_y": offset,
            "score": match["score"],
            "secondary_box": [0, y, w, h],
            "main_box": [0, match["y"], w, h],
            "score_passed": match["score"] >= min_match_score,
        })

    score_matches = [
        item for item in matches
        if item["score_passed"]
    ]

    result: dict[str, Any] = {
        "success": False,
        "scroll_type": scroll_type,
        "main_size": [main.shape[1], main.shape[0]],
        "secondary_size": [
            secondary.shape[1],
            secondary.shape[0],
        ],
        "selected_bubbles": len(selected_boxes),
        "matches": matches,
        "offset_y": None,
        "offset_deviation": None,
        "debug_dir": str(debug_dir),
    }

    if score_matches:
        offsets = np.array(
            [item["offset_y"] for item in score_matches],
            dtype=np.float64,
        )

        median_offset = float(np.median(offsets))
        deviations = np.abs(offsets - median_offset)
        max_deviation = float(np.max(deviations))

        result["offset_y"] = round(median_offset, 2)
        result["offset_deviation"] = round(max_deviation, 2)

        for item, deviation in zip(score_matches, deviations):
            item["offset_deviation"] = round(float(deviation), 2)
            item["position_passed"] = (
                deviation <= max_offset_deviation
            )

        # Require at least two independent bubble matches.
        result["success"] = (
            len(score_matches) >= 2
            and max_deviation <= max_offset_deviation
        )

    # ---------------- Debug visualization ----------------

    debug_path = Path(debug_dir)
    debug_path.mkdir(parents=True, exist_ok=True)

    main_vis = main.copy()
    secondary_vis = secondary.copy()

    for item in matches:
        color = (
            (0, 200, 0)
            if item["score_passed"]
            else (0, 0, 255)
        )

        _, y, w, h = item["secondary_box"]
        cv2.rectangle(
            secondary_vis,
            (0, y),
            (w - 1, y + h - 1),
            color,
            2,
        )

        my = item["main_y"]
        cv2.rectangle(
            main_vis,
            (0, my),
            (w - 1, my + h - 1),
            color,
            2,
        )

        cv2.putText(
            secondary_vis,
            f'#{item["index"]} score={item["score"]:.3f}',
            (8, max(20, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

        cv2.putText(
            main_vis,
            f'#{item["index"]} score={item["score"]:.3f}',
            (8, max(20, my - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    main_path = debug_path / "main_matches.jpg"
    secondary_path = debug_path / "secondary_matches.jpg"
    json_path = debug_path / "match_result.json"

    cv2.imwrite(str(main_path), main_vis)
    cv2.imwrite(str(secondary_path), secondary_vis)

    result["debug_images"] = {
        "main": str(main_path),
        "secondary": str(secondary_path),
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    result["debug_json"] = str(json_path)

    return result
