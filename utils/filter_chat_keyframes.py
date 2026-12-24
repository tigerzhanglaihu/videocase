"""按录屏时间扫描已裁剪的聊天正文，跟踪顶部或底部气泡。"""

from __future__ import annotations

import logging
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from loguru import logger as loguru_logger

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.chat_frame import read_image, save_image
from utils.frame_sort import frame_file_sort_key


logger = logging.getLogger(__name__)


def _debug_log(enabled: bool, *args: Any) -> None:
    if enabled:
        logger.debug(*args)


FindType = Literal["bottom", "top"]

IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}

BLUR_THRESHOLD = 5000.0
MOVEMENT_TOLERANCE_PX = 5.0


@dataclass
class AnchorMatch:
    found: bool
    score: float | None
    position: tuple[int, int] | None


@dataclass
class _Anchor:
    path: Path
    image: np.ndarray
    template: np.ndarray
    box: tuple[int, int, int, int]
    bubble: tuple[int, int, int, int]

    def distance(self, direction: Literal["up", "down"], height: int, match_y: int) -> int:
        """模板含外扩像素，距离只按实际气泡边界计算。"""
        dy = match_y - self.box[1]
        if direction == "up":
            return self.bubble[1] + dy
        return height - (self.bubble[3] + dy)


def filter_chat_keyframes_bidirectional(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    scroll_type: Literal["up", "down"],
    match_threshold: float = 0.80,
    movement_tolerance_px: float = MOVEMENT_TOLERANCE_PX,
    debug: bool = False,
    debug_dir: str | Path | None = None,
) -> list[Path]:
    """对已通过界面、裁剪、清晰度及去重处理的正文帧执行一次正序扫描。

    up 跟踪底部气泡到顶部，down 跟踪顶部气泡到底部。两路均按视频时间
    返回图片，保留首尾、失配和缺少完整气泡的帧。调试图不参与筛选。
    """
    if scroll_type not in ("up", "down"):
        raise ValueError("scroll_type must be 'up' or 'down'")
    _validate_match_threshold(match_threshold)
    if not np.isfinite(movement_tolerance_px) or movement_tolerance_px < 0:
        raise ValueError("movement_tolerance_px must be finite and non-negative")

    images = _collect_images(Path(input_dir))
    if not images:
        return []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = Path(debug_dir) if debug_dir is not None else output_dir / "annotated"
    if debug:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    selected = _filter_direction(
        images, scroll_type=scroll_type, match_threshold=match_threshold,
        movement_tolerance_px=movement_tolerance_px,
        annotated_dir=annotated_dir, debug=debug,
    )
    output_paths = []
    for source_path in selected:
        target_path = output_dir / source_path.name
        if source_path.resolve() != target_path.resolve():
            shutil.copy2(source_path, target_path)
        output_paths.append(target_path)
    _debug_log(debug, "Filtering completed: scroll_type=%s input=%d selected=%d",
               scroll_type, len(images), len(output_paths))
    return output_paths


def _filter_direction(
    images: list[Path],
    *,
    scroll_type: Literal["up", "down"],
    match_threshold: float,
    movement_tolerance_px: float,
    annotated_dir: Path,
    debug: bool,
) -> list[Path]:
    """锚点固定到本段结算。只在距离改善超过容差时更新候选。"""
    downward = scroll_type == "down"
    direction = "reverse" if downward else "forward"
    find_type: FindType = "top" if downward else "bottom"
    selected: set[Path] = set()
    anchor: _Anchor | None = None
    candidate: tuple[Path, int] | None = None

    for path in images:
        current = read_image(path)
        detected = find_nearest_message_box_in_image(current, find_type, _debug=debug)
        if detected is None:
            # 当前帧可能含图片、截断消息或时间分隔符，不允许无气泡就丢帧。
            if candidate is not None:
                selected.add(candidate[0])
            selected.add(path)
            anchor = candidate = None
            _debug_log(debug, "[%s] bubble missing; keep=%s reset", direction, path.name)
            continue

        if anchor is not None:
            match = locate_anchor(anchor.template, current, match_threshold)
            distance = None
            delta = None
            decision = "match_failed"
            if match.found and match.position is not None:
                distance = anchor.distance(scroll_type, current.shape[0], match.position[1])
                best = candidate[1] if candidate else anchor.distance(
                    scroll_type, anchor.image.shape[0], anchor.box[1],
                )
                delta = distance - best
                if delta < -movement_tolerance_px:
                    decision = "closer"
                elif delta > movement_tolerance_px:
                    decision = "rollback"
                else:
                    decision = "stationary"

            if debug:
                _debug_log(
                    True,
                    "[%s] frame=%s anchor=%s score=%s position=%s candidate=%s "
                    "distance=%s delta=%s decision=%s",
                    direction, path.name, anchor.path.name, match.score, match.position,
                    candidate[0].name if candidate else None, distance, delta, decision,
                )
                _save_anchor_comparison(
                    current, anchor.template, anchor.image, anchor.box, match,
                    path.name, annotated_dir, anchor_name=anchor.path.name,
                    reverse=downward, distance=distance, decision=decision,
                )

            if decision == "closer" and distance is not None:
                candidate = (path, distance)
                continue
            if decision == "stationary":
                continue

            # 失配或明显回退时保留最接近目标边缘的帧和当前帧。
            if candidate is not None:
                selected.add(candidate[0])
                candidate = None

        selected.add(path)
        bubble = detected["message_box"]
        box = _padded_anchor_box(current, bubble)
        x1, y1, x2, y2 = box
        anchor = _Anchor(path, current, current[y1:y2, x1:x2], box, bubble)
        _debug_log(debug, "[%s] initialize anchor=%s bubble_box=%s template_size=%s",
                   direction, path.name, bubble, (x2 - x1, y2 - y1))

    if candidate is not None:
        selected.add(candidate[0])
    if images:
        selected.add(images[-1])
    return [path for path in images if path in selected]


def _validate_match_threshold(match_threshold: float) -> None:
    if not 0.0 <= match_threshold <= 1.0:
        raise ValueError("match_threshold must be between 0 and 1")


def locate_anchor(
    anchor_image: str | Path | np.ndarray,
    next_image: str | Path | np.ndarray,
    match_threshold: float = 0.80,
) -> AnchorMatch:
    """在整张正文中定位模板，返回左上角坐标，不限定目标区域。"""
    _validate_match_threshold(match_threshold)
    anchor = read_image(anchor_image) if isinstance(anchor_image, (str, Path)) else anchor_image
    image = read_image(next_image) if isinstance(next_image, (str, Path)) else next_image
    anchor_gray = _to_gray(anchor)
    image_gray = _to_gray(image)
    if (
        not anchor_gray.size
        or anchor_gray.shape[0] > image_gray.shape[0]
        or anchor_gray.shape[1] > image_gray.shape[1]
        or np.std(anchor_gray) < 1e-6
    ):
        return AnchorMatch(False, None, None)
    result = cv2.matchTemplate(image_gray, anchor_gray, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(result)
    if not np.isfinite(score):
        return AnchorMatch(False, None, None)
    return AnchorMatch(score >= match_threshold, score, location)


def find_nearest_message_box_in_image(
    image: np.ndarray,
    find_type: FindType,
    *,
    min_width: int = 35,
    min_height: int = 18,
    min_area: int = 300,
    _debug: bool = False,
) -> dict[str, Any] | None:
    if find_type not in ("bottom", "top"):
        raise ValueError("find_type must be 'bottom' or 'top'")

    candidates = _detect_message_box_candidates(
        image, min_width=min_width, min_height=min_height, min_area=min_area, debug=_debug,
    )
    if not candidates:
        return None
    if find_type == "bottom":
        detection = max(candidates, key=lambda item: (item["box"][3], item["area"]))
    else:
        detection = min(candidates, key=lambda item: (item["box"][1], -item["area"]))
    return detection


def _detect_message_box_candidates(
    image: np.ndarray,
    *,
    min_width: int,
    min_height: int,
    min_area: int,
    debug: bool = False,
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

    effective_min_height = max(min_height, (height + 39) // 40)

    candidates: list[dict[str, Any]] = []

    for color_name, source_mask in (
        ("green", green_mask),
        ("white", white_mask),
        ("orange", orange_mask),
    ):
        mask = source_mask.copy()

        if color_name == "white":
            mask[:, :int(width * 0.16)] = 0
            mask[:, int(width * 0.82):] = 0

        count, _, stats, _ = cv2.connectedComponentsWithStats(
            mask,
            8,
        )

        for index in range(1, count):
            x, y, box_width, box_height, area = map(
                int,
                stats[index],
            )

            y2 = y + box_height

            if box_height < effective_min_height:
                _debug_log(
                    debug,
                    "[bubble] reject color=%s box=(%s,%s,%s,%s) reason=height actual=%s required=%s",
                    color_name,
                    x,
                    y,
                    x + box_width,
                    y2,
                    box_height,
                    effective_min_height,
                )
                continue

            if (
                box_width < min_width
                or area < min_area
            ):
                continue

            # 贴边的轮廓可能被截断，不作为新模板。缺少完整气泡时保留原帧。
            if y <= 1 or y2 >= height - 1:
                continue

            candidates.append({
                "box": (0, y, width, y2),
                "message_box": (
                    x,
                    y,
                    x + box_width,
                    y2,
                ),
                "color": color_name,
                "area": area,
            })

    return candidates


# ============================================================
# Chat bubble detection
# ============================================================

def _detect_bubbles(
    image: np.ndarray,
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    height, width = image.shape[:2]
    found = candidates
    if found is None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        masks = {
            "green": cv2.inRange(
                hsv,
                np.array([35, 35, 45]),
                np.array([90, 255, 255]),
            ),
            "white": cv2.inRange(
                hsv,
                np.array([0, 0, 238]),
                np.array([180, 65, 255]),
            ),
        }
        found = []

        for color, mask in masks.items():
            closed = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (25, 13)),
            )
            cleaned = cv2.morphologyEx(
                closed,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
            )
            contours, _ = cv2.findContours(
                cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                x, y, box_width, box_height = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                if _is_control_or_grid_box(
                    x, y, box_width, box_height, area, width, height
                ):
                    continue
                if (
                    y < height * 0.14
                    or y + box_height > height * 0.86
                    or box_width < 54
                    or box_height < 28
                    or box_width > width * 0.86
                    or box_height > height * 0.24
                    or area < 900
                    or area / max(1, box_width * box_height) < 0.28
                ):
                    continue
                if color == "white" and (
                    y > height * 0.82
                    or (box_width > width * 0.55 and box_height < 34)
                ):
                    continue

                box = [int(x), int(y), int(box_width), int(box_height)]
                side = _side(box, width, color)
                if side == "center" and color != "white":
                    continue
                bubble = {"box": box, "side": side, "color": color}
                duplicate = next(
                    (
                        item for item in found
                        if _overlap(box, item["box"])
                        >= min(
                            box[2] * box[3],
                            item["box"][2] * item["box"][3],
                        ) * 0.55
                    ),
                    None,
                )
                if duplicate is None:
                    found.append(bubble)
                else:
                    duplicate["box"] = _merge_box(duplicate["box"], box)

    ordered = sorted(found, key=lambda item: (item["box"][1], item["box"][0]))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    frame_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    min_sharpness = max(6.0, frame_sharpness * 0.08)
    clear: list[dict[str, Any]] = []
    for bubble in ordered:
        x, y, box_width, box_height = bubble["box"]
        if y < height * 0.14 or y + box_height > height * 0.86:
            bubble["is_clear"] = False
            continue
        crop = gray[y:y + box_height, x:x + box_width]
        inner = crop[3:-3, 3:-3] if crop.shape[0] > 6 and crop.shape[1] > 6 else crop
        sharpness = float(cv2.Laplacian(inner, cv2.CV_64F).var()) if inner.size else 0.0
        edge_density = (
            float(np.count_nonzero(cv2.Canny(inner, 40, 120)) / inner.size)
            if inner.size else 0.0
        )
        bubble["sharpness"] = round(sharpness, 2)
        bubble["is_clear"] = sharpness >= min_sharpness and edge_density >= 0.01
        if bubble["is_clear"] and bubble["side"] in {"left", "right"}:
            clear.append(bubble)

    vertical_order_valid = False
    side_distribution_valid = False
    for index, first in enumerate(clear):
        x1, y1, w1, h1 = first["box"]
        for second in clear[index + 1:]:
            x2, y2, w2, h2 = second["box"]
            vertical_gap = y2 - (y1 + h1)
            if vertical_gap >= height * 0.015:
                vertical_order_valid = True
                if first["side"] != second["side"]:
                    side_distribution_valid = True
                elif first["side"] == "left":
                    side_distribution_valid = abs(x1 - x2) <= width * 0.18
                else:
                    side_distribution_valid = abs((x1 + w1) - (x2 + w2)) <= width * 0.18
                if side_distribution_valid:
                    break
        if vertical_order_valid and side_distribution_valid:
            break

    repeated_card_rows = _has_repeated_card_rows(ordered)
    reasons: list[str] = []
    if len(clear) < 2:
        reasons.append("fewer_than_two_clear_bubbles")
    if not vertical_order_valid:
        reasons.append("bubbles_not_vertically_separated")
    if not side_distribution_valid:
        reasons.append("bubble_sides_not_chat_aligned")
    if repeated_card_rows:
        reasons.append("repeated_card_grid")

    return {
        "is_valid": (
            len(clear) >= 2
            and vertical_order_valid
            and side_distribution_valid
            and not repeated_card_rows
        ),
        "candidates": ordered,
        "clear_bubble_count": len(clear),
        "vertical_order_valid": vertical_order_valid,
        "side_distribution_valid": side_distribution_valid,
        "has_repeated_card_rows": repeated_card_rows,
        "reasons": reasons,
    }


def _has_repeated_card_rows(
    bubbles: list[dict[str, Any]],
) -> bool:
    boxes = [item["box"] for item in bubbles]
    row_centers: list[float] = []

    for box in boxes:
        x, y, w, h = box

        row_count = sum(
            1
            for other in boxes
            if other is not box
            and abs(
                (y + h / 2)
                - (other[1] + other[3] / 2)
            ) <= 0.30 * min(h, other[3])
            and abs(w - other[2]) <= 0.35 * max(w, other[2])
            and abs(x - other[0]) > 0.75 * min(w, other[2])
        )

        if row_count >= 2:
            row_centers.append(y + h / 2)

    return len(row_centers) >= 3


def _is_control_or_grid_box(
    x: int,
    y: int,
    w: int,
    h: int,
    area: float,
    img_w: int,
    img_h: int,
) -> bool:
    aspect_wh = w / max(h, 1)
    area_ratio = area / max(img_w * img_h, 1)

    if (
        0.72 <= aspect_wh <= 1.38
        and area_ratio >= 0.025
        and h >= img_h * 0.14
    ):
        return True

    if aspect_wh < 0.45 and h > img_h * 0.14:
        return True

    if (
        y > img_h * 0.65
        and area_ratio >= 0.03
        and 0.65 <= aspect_wh <= 1.50
    ):
        return True

    return False


def _detect_top_features(image: np.ndarray) -> dict[str, Any]:
    """Check for a chat-style title band and adjacent header controls."""
    height, width = image.shape[:2]
    # Start below the phone status/dynamic-island band so it cannot stand in
    # for a centered contact title.
    y1, y2 = int(height * 0.07), int(height * 0.17)
    roi = image[y1:y2, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)

    center = edges[:, int(width * 0.25):int(width * 0.75)]
    active_rows = np.mean(center > 0, axis=1) > 0.012
    title_row_count = int(np.count_nonzero(active_rows))
    center_closed = cv2.morphologyEx(
        center,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        center_closed,
        8,
    )
    title_components = [
        component_stats[index]
        for index in range(1, component_count)
        if int(component_stats[index, cv2.CC_STAT_AREA]) >= 3
        and int(component_stats[index, cv2.CC_STAT_WIDTH]) >= 2
        and int(component_stats[index, cv2.CC_STAT_HEIGHT]) >= 2
        and int(component_stats[index, cv2.CC_STAT_HEIGHT]) <= roi.shape[0] * 0.55
    ]
    title_width = (
        max(int(item[cv2.CC_STAT_LEFT] + item[cv2.CC_STAT_WIDTH]) for item in title_components)
        - min(int(item[cv2.CC_STAT_LEFT]) for item in title_components)
        if title_components else 0
    )
    title_band = (
        3 <= title_row_count <= max(5, int(roi.shape[0] * 0.55))
        and len(title_components) >= 2
        and title_width >= width * 0.04
    )

    def has_control(x1: float, x2: float) -> bool:
        region = edges[:, int(width * x1):int(width * x2)]
        if region.size == 0:
            return False
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            cv2.morphologyEx(
                region,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            ),
            8,
        )
        return any(
            int(stats[index, cv2.CC_STAT_AREA]) >= 4
            and int(stats[index, cv2.CC_STAT_WIDTH]) >= 2
            and int(stats[index, cv2.CC_STAT_HEIGHT]) >= 2
            for index in range(1, count)
        )

    left_control = has_control(0.02, 0.22)
    right_control = has_control(0.78, 0.98)
    side_control = left_control or right_control
    reasons = []
    if not title_band:
        reasons.append("missing_center_title_band")
    if not side_control:
        reasons.append("missing_header_side_control")

    return {
        "is_valid": title_band and side_control,
        "roi_y": [y1, y2],
        "title_active_rows": title_row_count,
        "title_component_count": len(title_components),
        "title_width": title_width,
        "has_left_control": left_control,
        "has_right_control": right_control,
        "has_title_band": title_band,
        "reasons": reasons,
    }


def _detect_bottom_features(image: np.ndarray) -> dict[str, Any]:
    """Check for a bottom message composer and at least one adjacent control."""
    height, width = image.shape[:2]
    y1, y2 = int(height * 0.86), int(height * 0.99)
    roi = image[y1:y2, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    background = float(np.median(gray))
    contrast = (
        np.abs(gray.astype(np.float32) - background) >= 6.0
    ).astype(np.uint8) * 255
    combined = cv2.bitwise_or(edges, contrast)
    closed = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)),
    )
    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    composer_candidates: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, local_y, box_width, box_height = cv2.boundingRect(contour)
        center_y = (y1 + local_y + box_height / 2) / max(height, 1)
        aspect_ratio = box_width / max(box_height, 1)
        if (
            0.36 <= box_width / max(width, 1) <= 0.82
            and 0.02 <= box_height / max(height, 1) <= 0.095
            and aspect_ratio >= 3.0
            and 0.88 <= center_y <= 0.98
        ):
            composer_candidates.append((x, y1 + local_y, box_width, box_height))

    composer = max(composer_candidates, key=lambda box: box[2] * box[3], default=None)
    left_control = False
    right_control = False
    if composer is not None:
        _, composer_y, _, composer_height = composer
        center_y = composer_y + composer_height // 2 - y1
        band_half_height = max(1, int(height * 0.055))
        band_top = max(0, center_y - band_half_height)
        band_bottom = min(edges.shape[0], center_y + band_half_height)

        def side_has_control(x1: float, x2: float) -> bool:
            region = edges[
                band_top:band_bottom,
                int(width * x1):int(width * x2),
            ]
            return region.size > 0 and np.count_nonzero(region) >= 8

        left_control = side_has_control(0.02, 0.17)
        right_control = side_has_control(0.83, 0.98)

    has_adjacent_control = left_control or right_control
    reasons = []
    if composer is None:
        reasons.append("missing_composer_field")
    if composer is not None and not has_adjacent_control:
        reasons.append("missing_composer_side_control")

    return {
        "is_valid": composer is not None and has_adjacent_control,
        "roi_y": [y1, y2],
        "composer_box": list(composer) if composer is not None else None,
        "has_left_control": left_control,
        "has_right_control": right_control,
        "has_adjacent_control": has_adjacent_control,
        "reasons": reasons,
    }


def _side(
    box: list[int],
    image_width: int,
    color: str,
) -> str:
    x, _, width, _ = box

    center = x + width / 2

    left_gap = x
    right_gap = max(0, image_width - x - width)

    if (
        right_gap <= max(18, left_gap * 0.55)
        and center > image_width * 0.45
    ):
        return "right"

    if (
        left_gap <= max(18, right_gap * 0.55)
        and center < image_width * 0.55
    ):
        return "left"

    if color == "green" and center > image_width * 0.45:
        return "right"

    if center < image_width * 0.48:
        return "left"

    if center > image_width * 0.52:
        return "right"

    return "center"


def _overlap(a: list[int], b: list[int]) -> int:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])

    return max(0, x2 - x1) * max(0, y2 - y1)


def _merge_box(a: list[int], b: list[int]) -> list[int]:
    x1 = min(a[0], b[0])
    y1 = min(a[1], b[1])

    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])

    return [x1, y1, x2 - x1, y2 - y1]


# ============================================================
# Chat-frame classification
# ============================================================

def observe_chat_frame_visual(
    image: np.ndarray,
    frame_index: int,
    timestamp: float,
    *,
    bubbles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    height, width = image.shape[:2]

    bubble_features = _detect_bubbles(image, bubbles)
    bubbles = bubble_features["candidates"]
    top_features = _detect_top_features(image)
    bottom_features = _detect_bottom_features(image)

    left_count = sum(
        item["side"] == "left" for item in bubbles
    )
    right_count = sum(
        item["side"] == "right" for item in bubbles
    )
    center_count = sum(
        item["side"] == "center" for item in bubbles
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    target_width = 540
    target_height = max(
        1,
        round(height * target_width / max(width, 1)),
    )

    edges = cv2.resize(
        edges,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )

    row_density = edges.mean(axis=1) / 255.0
    active_row_ratio = float(
        np.mean(row_density > 0.025)
    )

    content_start = int(target_height * 0.10)
    content_end = int(target_height * 0.88)

    active_content_rows = (
        row_density[content_start:content_end] > 0.025
    )

    active_row_starts = int(
        np.sum(
            active_content_rows
            & ~np.r_[False, active_content_rows[:-1]]
        )
    )

    has_text_block_candidate = (
        active_row_starts >= 3
        and 0.08 <= active_row_ratio <= 0.75
    )

    bilateral = left_count > 0 and right_count > 0

    has_green = any(
        item["color"] == "green"
        for item in bubbles
    )

    repeated_card_rows = bubble_features["has_repeated_card_rows"]

    score = 0.25 if len(bubbles) >= 2 else 0.0

    if len(bubbles) >= 4:
        score += 0.10

    if has_text_block_candidate and not bubbles:
        score += 0.25

    if bilateral:
        score += 0.25

    if has_green:
        score += 0.15

    aspect_ratio = height / max(width, 1)

    if (
        1.2 <= aspect_ratio <= 4.5
        and 0.10 <= active_row_ratio <= 0.75
    ):
        score += 0.15

    if repeated_card_rows:
        score -= 0.55

    score = round(
        max(0.0, min(1.0, score)),
        4,
    )

    is_chat = (
        top_features["is_valid"]
        and bottom_features["is_valid"]
        and bubble_features["is_valid"]
    )

    features = {
        "is_chat_frame": is_chat,
        "chat_score": score,
        "aspect_ratio": round(aspect_ratio, 3),
        "active_row_ratio": round(active_row_ratio, 3),
        "bubble_count": len(bubbles),
        "left_bubble_count": left_count,
        "right_bubble_count": right_count,
        "center_bubble_count": center_count,
        "has_green_bubble": has_green,
        "has_repeated_card_rows": repeated_card_rows,
        "has_text_block_candidate": has_text_block_candidate,
        "top_features": top_features,
        "bottom_features": bottom_features,
        "bubble_features": bubble_features,
        "top_valid": top_features["is_valid"],
        "bottom_valid": bottom_features["is_valid"],
        "bubbles_valid": bubble_features["is_valid"],
        "reasons": [
            *top_features["reasons"],
            *bottom_features["reasons"],
            *bubble_features["reasons"],
        ],
    }

    return {
        "frame_index": frame_index,
        "timestamp": timestamp,
        "frame_id": frame_index,
        "video_time": timestamp,
        "frame_size": {
            "width": int(width),
            "height": int(height),
        },
        "is_chat_frame": is_chat,
        "chat_score": score,
        "visual_features": features,
        "bubbles": bubbles,
        "texts": [],
        "messages": [],
        "date_separators": [],
    }


def is_chat_observation(
    observation: dict,
    image_shape: tuple[int, ...],
    *,
    source: str = "<frame>",
) -> bool:
    height, width = image_shape[:2]

    if height <= 0 or width <= 0:
        return False

    features = observation.get("visual_features")

    if not isinstance(features, dict):
        return False

    return (
        features.get("top_valid") is True
        and features.get("bottom_valid") is True
        and features.get("bubbles_valid") is True
    )


# ============================================================
# Blur detection
# ============================================================

def is_blurry(
    image: np.ndarray,
    threshold: float = BLUR_THRESHOLD,
    *,
    debug: bool = False,
    frame_name: str = "<unknown>",
) -> dict[str, bool | float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    score = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F,
            ksize=3,
        ).var()
    )

    blurry = score < threshold
    if debug:
        loguru_logger.debug(
            "[blur_check] frame={} score={} threshold={} decision={}",
            frame_name,
            round(score, 2),
            threshold,
            "drop" if blurry else "keep",
        )

    return {
        "is_blurry": blurry,
        "score": round(score, 2),
    }


# ============================================================
# Image utilities
# ============================================================

def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image

    if image.ndim != 3:
        raise ValueError("Unsupported image dimensions")

    if image.shape[2] == 4:
        return cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2GRAY,
        )

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def _padded_anchor_box(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    padding: int = 6,
) -> tuple[int, int, int, int]:
    """Add a small margin around the detected bubble without including the row."""
    x1, y1, x2, y2 = map(int, box)
    height, width = image.shape[:2]
    return (
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(width, x2 + padding),
        min(height, y2 + padding),
    )


def _collect_images(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    if not input_dir.is_dir():
        raise NotADirectoryError(str(input_dir))

    return sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=frame_file_sort_key,
    )


# ============================================================
# Debug output
# ============================================================

def _save_anchor_comparison(
    current: np.ndarray,
    anchor: np.ndarray,
    anchor_source_image: np.ndarray,
    anchor_box: tuple[int, int, int, int],
    match: AnchorMatch,
    image_name: str,
    annotated_dir: Path,
    *,
    anchor_name: str | None,
    reverse: bool,
    distance: int | None,
    decision: str,
) -> None:
    """
    保存 Anchor 匹配调试图。

    左侧：当前帧。
    右侧：锚点来源原图，并框出实际气泡位置。
    当前帧中绘制匹配位置。
    """
    annotated = current.copy()

    anchor_h, anchor_w = anchor.shape[:2]
    if match.position is not None:
        x, y = match.position
        cv2.rectangle(
            annotated,
            (x, y),
            (
                min(annotated.shape[1] - 1, x + anchor_w),
                min(annotated.shape[0] - 1, y + anchor_h),
            ),
            (0, 255, 0) if match.found else (0, 0, 255),
            2,
        )

    label = (
        f"score={match.score:.3f}"
        if match.score is not None
        else "score=None"
    )

    status = "matched" if match.found else "match failed"
    label = f"{status} {label} dist={distance} {decision}"
    cv2.putText(
        annotated,
        label[:120],
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    safe_name = re.sub(
        r'[<>:"/\\|?*]',
        "_",
        image_name,
    )

    direction = "reverse" if reverse else "forward"

    right = anchor_source_image.copy()
    if right.ndim == 2:
        right = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    bubble_x1, bubble_y1, bubble_x2, bubble_y2 = anchor_box
    cv2.rectangle(
        right,
        (bubble_x1, bubble_y1),
        (min(right.shape[1] - 1, bubble_x2), min(right.shape[0] - 1, bubble_y2)),
        (255, 0, 255),
        3,
    )
    cv2.putText(
        right,
        "anchor bubble",
        (max(0, bubble_x1), max(20, bubble_y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 255),
        2,
    )
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)
    target_height = max(annotated.shape[0], right.shape[0])
    left_panel = np.zeros((target_height, annotated.shape[1], 3), dtype=np.uint8)
    right_panel = np.zeros((target_height, right.shape[1], 3), dtype=np.uint8)
    left_panel[:annotated.shape[0], :, :] = annotated
    right_panel[:right.shape[0], :, :] = right
    comparison = np.hstack((left_panel, right_panel))
    cv2.putText(comparison, f"frame={image_name} anchor={anchor_name or 'unknown'}",
                (10, target_height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    save_image(comparison, annotated_dir / f"{direction}_{safe_name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="从已裁剪去重的正文目录筛选关键帧")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--scroll-type", choices=("up", "down"), required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    for path in filter_chat_keyframes_bidirectional(
        args.input_dir, args.output_dir, scroll_type=args.scroll_type, debug=args.debug,
    ):
        print(path)
