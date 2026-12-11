
from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from loguru import logger as loguru_logger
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
    at_top: bool


@dataclass
class DirectionResult:
    keyframes: list[Path]
    initialized: bool = False


# ============================================================
# Public API
# ============================================================

def filter_chat_keyframes_bidirectional(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    search_top_ratio: float = 0.05,
    search_bottom_ratio: float = 0.92,
    match_threshold: float = 0.80,
    top_threshold: float = 0.25,
    movement_tolerance_px: float = MOVEMENT_TOLERANCE_PX,
    scroll_type: Literal["up", "down"],
    chat_top_ratio: float = 0.12,
    chat_bottom_ratio: float = 0.92,
    min_width: int = 35,
    min_height: int = 18,
    min_area: int = 300,
    chat_frames_prevalidated: bool = False,
    prepared_frames: dict[
        str,
        tuple[
            bool,
            tuple[int, int, int, int] | None,
            tuple[int, int, int, int] | None,
        ],
    ] | None = None,
    debug: bool = False,
    debug_dir: str | Path | None = None,
) -> list[Path]:
    """
    按指定滚动方向筛选聊天关键帧。

    正向：
        Anchor 从当前帧底部消息框提取。
        在下一帧中寻找 Anchor。
        Anchor 向顶部移动时更新 Candidate。

    反向：
        Anchor 从当前帧顶部消息框提取。
        在上一帧中寻找 Anchor。
        Anchor 向底部移动时更新 Candidate。

    prepared_frames:
        {
            filename: (
                is_blurry,
                bottom_crop,
                top_crop,
            )
        }

        crop 格式为 (x1, y1, x2, y2)，表示气泡边界框。

    Returns:
        输出目录中的关键帧 Path 列表。
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if scroll_type not in {"up", "down"}:
        raise ValueError("scroll_type must be 'up' or 'down'")

    images = _collect_images(input_dir)
    if not images:
        return []

    _validate_filter_parameters(
        match_threshold,
        top_threshold,
        movement_tolerance_px,
        search_top_ratio,
        search_bottom_ratio,
        chat_top_ratio,
        chat_bottom_ratio,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    annotated_dir = Path(debug_dir) if debug_dir is not None else output_dir / "annotated"
    if debug:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    # up scans forward from a bottom anchor; down scans backward from a top anchor.
    result = _filter_direction(
        images,
        reverse=(scroll_type == "down"),
        search_top_ratio=search_top_ratio,
        search_bottom_ratio=search_bottom_ratio,
        match_threshold=match_threshold,
        top_threshold=top_threshold,
        movement_tolerance_px=movement_tolerance_px,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        chat_frames_prevalidated=chat_frames_prevalidated,
        prepared_frames=prepared_frames,
        annotated_dir=annotated_dir,
        debug=debug,
    )

    selected = {path.name: path for path in result.keyframes}

    ordered = sorted(
        selected.values(),
        key=_image_sort_key,
    )

    # 统一复制到输出目录。
    output_paths: list[Path] = []

    for source_path in ordered:
        target_path = output_dir / source_path.name

        if source_path.resolve() != target_path.resolve():
            shutil.copy2(source_path, target_path)

        output_paths.append(target_path)

    if debug:
        _debug_log(True, "Filtering completed: scroll_type=%s input=%d selected=%d",
                   scroll_type, len(images), len(output_paths))

    return output_paths


# ============================================================
# Directional state machine
# ============================================================

def _filter_direction(
    images: list[Path],
    *,
    reverse: bool,
    search_top_ratio: float,
    search_bottom_ratio: float,
    match_threshold: float,
    top_threshold: float,
    movement_tolerance_px: float,
    chat_top_ratio: float,
    chat_bottom_ratio: float,
    min_width: int,
    min_height: int,
    min_area: int,
    chat_frames_prevalidated: bool,
    prepared_frames: dict | None,
    annotated_dir: Path,
    debug: bool,
) -> DirectionResult:
    ordered_images = list(reversed(images)) if reverse else list(images)

    direction_name = "reverse" if reverse else "forward"
    find_type: FindType = "top" if reverse else "bottom"

    keyframes: list[Path] = []

    anchor: np.ndarray | None = None
    anchor_name: str | None = None
    anchor_source_image: np.ndarray | None = None
    anchor_box: tuple[int, int, int, int] | None = None

    # Candidate 保存原图路径和 Anchor 在当前图中的 Y 坐标。
    candidate: tuple[Path, int] | None = None

    # 只有整个方向的第一张有效图可以作为初始化首帧。
    first_valid_frame_retained = False

    for order_index, image_path in enumerate(ordered_images):
        try:
            current = read_image(image_path)
        except ValueError:
            logger.warning(
                "[%s] Cannot read image: %s",
                direction_name,
                image_path.name,
            )

            if candidate is not None:
                _append_keyframe(keyframes, candidate[0])
                candidate = None

            anchor = None
            anchor_name = None
            anchor_source_image = None
            anchor_box = None
            continue

        # ----------------------------------------------------
        # 1. 模糊检测
        # ----------------------------------------------------
        if prepared_frames is None:
            blur_result = is_blurry(
                current,
                debug=debug,
                frame_name=image_path.name,
            )
            frame_is_blurry = bool(blur_result["is_blurry"])
            blur_score = blur_result["score"]
            frame_anchor = None
            frame_anchor_box = None
        else:
            prepared = prepared_frames.get(image_path.name)

            if prepared is None:
                if candidate is not None:
                    _append_keyframe(keyframes, candidate[0])
                candidate = None
                anchor = None
                anchor_name = None
                anchor_source_image = None
                anchor_box = None
                _debug_log(debug,
                           "[%s] prepared data missing; reset state frame=%s",
                           direction_name, image_path.name)
                continue

            frame_is_blurry, bottom_crop, top_crop = prepared
            crop = top_crop if reverse else bottom_crop

            frame_anchor = (
                None if crop is None
                else _crop_anchor(current, crop)
            )
            frame_anchor_box = crop

            blur_score = "cached"

        if frame_is_blurry:
            _debug_log(debug,
                "[%s] blurry frame=%s score=%s",
                direction_name,
                image_path.name,
                blur_score,
            )
            # 模糊图不改变 Anchor/Candidate。
            continue

        # ----------------------------------------------------
        # 2. 聊天画面判断
        # ----------------------------------------------------
        observation = None

        if not chat_frames_prevalidated:
            frame_index, timestamp = _frame_identity(
                image_path,
                order_index,
            )

            observation = observe_chat_frame_visual(
                current,
                frame_index,
                timestamp,
            )

            if not is_chat_observation(
                observation,
                current.shape,
                source=image_path.name,
            ):
                _debug_log(
                    debug,
                    "[%s] chat validation failed; drop frame=%s",
                    direction_name,
                    image_path.name,
                )
                # 非聊天画面不充当新锚点；保留已有锚点供短暂遮挡后续匹配。
                continue

        # ----------------------------------------------------
        # 3. 提取当前帧 Anchor
        # ----------------------------------------------------
        if prepared_frames is None:
            detection = find_nearest_message_box_in_image(
                current,
                find_type,
                _debug=debug,
                chat_top_ratio=chat_top_ratio,
                chat_bottom_ratio=chat_bottom_ratio,
                min_width=min_width,
                min_height=min_height,
                min_area=min_area,
            )

            if detection is None:
                _debug_log(debug,
                    "[%s] bubble missing; drop frame=%s and close segment",
                    direction_name,
                    image_path.name,
                )

                if candidate is not None:
                    _append_keyframe(keyframes, candidate[0])
                    candidate = None

                anchor = None
                anchor_name = None
                anchor_source_image = None
                anchor_box = None
                continue

            bubble_box = detection.get("message_box") or detection["box"]
            frame_anchor_box = tuple(map(int, bubble_box))
            frame_anchor = _crop_anchor(
                current,
                _padded_anchor_box(current, frame_anchor_box),
            )
            _debug_log(
                debug,
                "[%s] anchor detected frame=%s bubble_box=%s template_size=%s",
                direction_name,
                image_path.name,
                bubble_box,
                None if frame_anchor is None else (frame_anchor.shape[1], frame_anchor.shape[0]),
            )

        elif frame_anchor is None:
            _debug_log(debug,
                "[%s] prepared anchor missing: %s",
                direction_name,
                image_path.name,
            )

            if candidate is not None:
                _append_keyframe(keyframes, candidate[0])
                candidate = None

            anchor = None
            anchor_name = None
            anchor_source_image = None
            anchor_box = None
            continue

        if frame_anchor is None or frame_anchor.size == 0:
            _debug_log(
                debug,
                "[%s] invalid bubble crop; drop frame=%s and close segment",
                direction_name,
                image_path.name,
            )
            if candidate is not None:
                _append_keyframe(keyframes, candidate[0])
                candidate = None

            anchor = None
            anchor_name = None
            anchor_source_image = None
            anchor_box = None
            continue

        # ----------------------------------------------------
        # 4. 初始化 Anchor
        # ----------------------------------------------------
        if anchor is None:
            if not first_valid_frame_retained:
                _append_keyframe(keyframes, image_path)
                first_valid_frame_retained = True

            anchor = frame_anchor
            anchor_name = image_path.name
            anchor_source_image = current
            anchor_box = frame_anchor_box

            _debug_log(debug,
                "[%s] initialize anchor=%s",
                direction_name,
                anchor_name,
            )
            continue

        # ----------------------------------------------------
        # 5. 在当前图片中定位 Anchor
        # ----------------------------------------------------
        match = locate_anchor(
            anchor,
            current,
            match_threshold=match_threshold,
            top_threshold=top_threshold,
            search_top_ratio=search_top_ratio,
            search_bottom_ratio=search_bottom_ratio,
        )

        edge_boundary = int(
            current.shape[0] * (1.0 - top_threshold)
        )

        edge_reached = (
            match.found
            and match.position is not None
            and (
                match.position[1] + anchor.shape[0] >= edge_boundary
                if reverse
                else match.at_top
            )
        )

        if debug:
            candidate_name = candidate[0].name if candidate is not None else None
            candidate_y = candidate[1] if candidate is not None else None
            delta_y = (
                match.position[1] - candidate_y
                if match.position is not None and candidate_y is not None
                else None
            )
            logger.debug(
                "[%s] frame=%s anchor=%s score=%s position=%s candidate=%s candidate_y=%s delta_y=%s edge=%s",
                direction_name, image_path.name, anchor_name, match.score,
                match.position, candidate_name, candidate_y, delta_y, edge_reached,
            )

        if debug and anchor_source_image is not None and anchor_box is not None:
            _save_anchor_comparison(
                current,
                anchor,
                anchor_source_image,
                anchor_box,
                match,
                image_path.name,
                annotated_dir,
                anchor_name=anchor_name,
                match_threshold=match_threshold,
                reverse=reverse,
                edge_reached=edge_reached,
            )

        # ----------------------------------------------------
        # 6. Anchor 匹配失败
        # ----------------------------------------------------
        if not match.found or match.position is None:
            if candidate is not None:
                _append_keyframe(keyframes, candidate[0])
                candidate = None

            _debug_log(debug,
                "[%s] match failed; re-anchor at %s",
                direction_name,
                image_path.name,
            )

            # 当前帧开启新分段，重建锚点并保留边界帧，避免丢失新内容。
            anchor = frame_anchor
            anchor_name = image_path.name
            anchor_source_image = current
            anchor_box = frame_anchor_box
            _append_keyframe(keyframes, image_path)
            continue

        position_y = match.position[1]

        # ----------------------------------------------------
        # 7. Anchor 尚未到达目标边缘
        # ----------------------------------------------------
        if not edge_reached:
            if candidate is not None:
                _append_keyframe(keyframes, candidate[0])
                candidate = None

                anchor = frame_anchor
                anchor_name = image_path.name
                anchor_source_image = current
                anchor_box = frame_anchor_box
                _append_keyframe(keyframes, image_path)

                _debug_log(debug,
                    "[%s] candidate flushed; re-anchor=%s",
                    direction_name,
                    image_path.name,
                )
            else:
                _debug_log(debug,
                    "[%s] edge not reached; skip=%s",
                    direction_name,
                    image_path.name,
                )

            continue

        # ----------------------------------------------------
        # 8. Candidate 位置比较
        # ----------------------------------------------------
        if candidate is None:
            candidate = (image_path, position_y)

            _debug_log(debug,
                "[%s] candidate initialized=%s y=%d",
                direction_name,
                image_path.name,
                position_y,
            )
            continue

        candidate_path, candidate_y = candidate
        delta_y = position_y - candidate_y
        tolerance = movement_tolerance_px

        if not reverse:
            # 正向：
            # Y 越小，表示 Anchor 越靠近顶部。
            if delta_y < -tolerance:
                candidate = (image_path, position_y)

                _debug_log(debug,
                    "[forward] candidate updated=%s y=%d delta=%d",
                    image_path.name,
                    position_y,
                    delta_y,
                )

            elif delta_y > tolerance:
                # 超过容差向下回退，结束当前分段。
                _append_keyframe(keyframes, candidate_path)
                candidate = None

                anchor = frame_anchor
                anchor_name = image_path.name
                anchor_source_image = current
                anchor_box = frame_anchor_box
                _append_keyframe(keyframes, image_path)

                _debug_log(debug,
                    "[forward] rollback; keep=%s re-anchor=%s",
                    candidate_path.name,
                    image_path.name,
                )

            else:
                # ±5px 范围内视为位置不变。
                _debug_log(debug,
                    "[forward] movement within tolerance: %s",
                    image_path.name,
                )

        else:
            # 反向：
            # Y 越大，表示 Anchor 越靠近底部。
            if delta_y > tolerance:
                candidate = (image_path, position_y)

                _debug_log(debug,
                    "[reverse] candidate updated=%s y=%d delta=%d",
                    image_path.name,
                    position_y,
                    delta_y,
                )

            elif delta_y < -tolerance:
                # 超过容差向上回退，结束当前分段。
                _append_keyframe(keyframes, candidate_path)
                candidate = None

                anchor = frame_anchor
                anchor_name = image_path.name
                anchor_source_image = current
                anchor_box = frame_anchor_box
                _append_keyframe(keyframes, image_path)

                _debug_log(debug,
                    "[reverse] rollback; keep=%s re-anchor=%s",
                    candidate_path.name,
                    image_path.name,
                )

            else:
                _debug_log(debug,
                    "[reverse] movement within tolerance: %s",
                    image_path.name,
                )

    # --------------------------------------------------------
    # 9. 视频尾部处理
    # --------------------------------------------------------
    if candidate is not None:
        _append_keyframe(keyframes, candidate[0])

    elif anchor is not None and anchor_name is not None:
        # 没有 Candidate 时保留当前 Anchor。
        anchor_path = next(
            (
                path for path in ordered_images
                if path.name == anchor_name
            ),
            None,
        )

        if anchor_path is not None:
            _append_keyframe(keyframes, anchor_path)

    _debug_log(debug,
        "[%s] completed: %d keyframes",
        direction_name,
        len(keyframes),
    )

    return DirectionResult(keyframes=keyframes)


# ============================================================
# Anchor matching
# ============================================================

def locate_anchor(
    anchor_image: str | Path | np.ndarray,
    next_image: str | Path | np.ndarray,
    match_threshold: float = 0.80,
    top_threshold: float = 0.25,
    search_top_ratio: float = 0.05,
    search_bottom_ratio: float = 0.92,
) -> AnchorMatch:
    _validate_match_parameters(
        match_threshold,
        top_threshold,
        search_top_ratio,
        search_bottom_ratio,
    )

    anchor = (
        read_image(anchor_image)
        if isinstance(anchor_image, (str, Path))
        else anchor_image
    )

    image = (
        read_image(next_image)
        if isinstance(next_image, (str, Path))
        else next_image
    )

    anchor_gray = _to_gray(anchor)
    image_gray = _to_gray(image)

    height, width = image_gray.shape
    anchor_height, anchor_width = anchor_gray.shape

    search_y1 = int(height * search_top_ratio)
    search_y2 = int(height * search_bottom_ratio)

    search_area = image_gray[search_y1:search_y2, :]

    if (
        search_area.size == 0
        or anchor_height > search_area.shape[0]
        or anchor_width > search_area.shape[1]
    ):
        return AnchorMatch(False, None, None, False)

    if float(np.std(anchor_gray)) < 1e-6:
        return AnchorMatch(False, None, None, False)

    result = cv2.matchTemplate(
        search_area,
        anchor_gray,
        cv2.TM_CCOEFF_NORMED,
    )

    _, maximum, _, location = cv2.minMaxLoc(result)

    score = float(maximum)

    if not np.isfinite(score):
        return AnchorMatch(False, None, None, False)

    x = int(location[0])
    y = search_y1 + int(location[1])

    found = score >= match_threshold

    return AnchorMatch(
        found=found,
        score=score,
        position=(x, y),
        at_top=(
            found
            and y <= int(height * top_threshold)
        ),
    )


# ============================================================
# Message box detection
# ============================================================

def find_nearest_message_box_in_image(
    image: np.ndarray,
    find_type: FindType,
    *,
    chat_top_ratio: float = 0.12,
    chat_bottom_ratio: float = 0.92,
    min_width: int = 35,
    min_height: int = 18,
    min_area: int = 300,
    padding_y: int = 5,
    _debug: bool = False,
) -> dict[str, Any] | None:
    if find_type not in ("bottom", "top"):
        raise ValueError("find_type must be 'bottom' or 'top'")

    _validate_ratio(chat_top_ratio, "chat_top_ratio")
    _validate_ratio(chat_bottom_ratio, "chat_bottom_ratio")

    if chat_top_ratio >= chat_bottom_ratio:
        raise ValueError("chat_top_ratio must be smaller than chat_bottom_ratio")

    detection = _detect_message_box(
        image,
        find_type,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        debug=_debug,
    )

    if detection is None:
        return None

    _, y1, _, y2 = detection["box"]

    crop_y1 = max(0, y1 - padding_y)
    crop_y2 = min(image.shape[0], y2 + padding_y)

    detection["box"] = (
        0,
        crop_y1,
        image.shape[1],
        crop_y2,
    )

    detection["anchor_image"] = image[
        crop_y1:crop_y2, :, :
    ].copy()

    return detection


def _detect_message_box(
    image: np.ndarray,
    find_type: FindType,
    *,
    chat_top_ratio: float,
    chat_bottom_ratio: float,
    min_width: int,
    min_height: int,
    min_area: int,
    debug: bool,
) -> dict[str, Any] | None:
    return _detect_message_boxes(
        image,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        debug=debug,
    )[find_type]


def _detect_message_boxes(
    image: np.ndarray,
    *,
    chat_top_ratio: float,
    chat_bottom_ratio: float,
    min_width: int,
    min_height: int,
    min_area: int,
    debug: bool,
) -> dict[FindType, dict[str, Any] | None]:
    candidates = _detect_message_box_candidates(
        image,
        chat_top_ratio=chat_top_ratio,
        chat_bottom_ratio=chat_bottom_ratio,
        min_width=min_width,
        min_height=min_height,
        min_area=min_area,
        allow_bottom_clipped=False,
        debug=debug,
    )

    if not candidates:
        return {"bottom": None, "top": None}

    targets = {
        "bottom": max(
            candidates,
            key=lambda item: (item["box"][3], item["area"]),
        ),
        "top": min(
            candidates,
            key=lambda item: (item["box"][1], -item["area"]),
        ),
    }

    return {
        find_type: {
            key: target[key]
            for key in ("box", "message_box", "color")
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

    top = int(height * chat_top_ratio)
    bottom = int(height * chat_bottom_ratio)
    effective_min_height = max(min_height, (height + 39) // 40)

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

            if (
                y <= top + 1
                or (
                    not allow_bottom_clipped
                    and y2 >= bottom - 1
                )
            ):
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

def read_image(path: str | Path) -> np.ndarray:
    path = Path(path)

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    return image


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


def _crop_anchor(
    image: np.ndarray,
    crop: tuple[int, int, int, int],
) -> np.ndarray | None:
    x1, y1, x2, y2 = crop
    height, width = image.shape[:2]

    x1 = max(0, min(width, int(x1)))
    y1 = max(0, min(height, int(y1)))
    x2 = max(0, min(width, int(x2)))
    y2 = max(0, min(height, int(y2)))

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2, :].copy()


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
        key=_image_sort_key,
    )


def _append_keyframe(
    keyframes: list[Path],
    path: Path,
) -> None:
    if not any(item.name == path.name for item in keyframes):
        keyframes.append(path)


def _image_sort_key(path: Path) -> tuple:
    """Sort frames by numeric frame index and timestamp."""
    return frame_file_sort_key(path)


def _frame_identity(
    image_path: Path,
    order_index: int,
) -> tuple[int, float]:
    """
    尝试从文件名提取帧序号和时间。

    文件名没有时间信息时，timestamp 使用 0。
    这里只用于视觉观察元数据，不参与关键帧排序。
    """
    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        image_path.stem,
    )

    frame_index = (
        int(float(numbers[0]))
        if numbers
        else order_index
    )

    timestamp = (
        float(numbers[-1])
        if len(numbers) >= 2
        else 0.0
    )

    return frame_index, timestamp


# ============================================================
# Validation
# ============================================================

def _validate_filter_parameters(
    match_threshold: float,
    top_threshold: float,
    movement_tolerance_px: float,
    search_top_ratio: float,
    search_bottom_ratio: float,
    chat_top_ratio: float,
    chat_bottom_ratio: float,
) -> None:
    _validate_match_parameters(
        match_threshold,
        top_threshold,
        search_top_ratio,
        search_bottom_ratio,
    )

    _validate_ratio(chat_top_ratio, "chat_top_ratio")
    _validate_ratio(chat_bottom_ratio, "chat_bottom_ratio")

    if chat_top_ratio >= chat_bottom_ratio:
        raise ValueError(
            "chat_top_ratio must be smaller than chat_bottom_ratio"
        )

    if movement_tolerance_px < 0:
        raise ValueError(
            "movement_tolerance_px cannot be negative"
        )


def _validate_match_parameters(
    match_threshold: float,
    top_threshold: float,
    search_top_ratio: float,
    search_bottom_ratio: float,
) -> None:
    if not 0.0 <= match_threshold <= 1.0:
        raise ValueError(
            "match_threshold must be between 0 and 1"
        )

    _validate_ratio(top_threshold, "top_threshold")
    _validate_ratio(search_top_ratio, "search_top_ratio")
    _validate_ratio(search_bottom_ratio, "search_bottom_ratio")

    if search_top_ratio >= search_bottom_ratio:
        raise ValueError(
            "search_top_ratio must be smaller than search_bottom_ratio"
        )


def _validate_ratio(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{name} must be between 0 and 1"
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
    match_threshold: float,
    reverse: bool,
    edge_reached: bool,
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
    label = f"{status} {label} anchor={anchor_name or 'unknown'} edge={edge_reached}"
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
    cv2.imwrite(str(annotated_dir / f"{direction}_{safe_name}"), comparison)


if __name__ =="__main__":

    keyframes = filter_chat_keyframes_bidirectional(
        input_dir=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261209_224403_512537_f4eacaca\frames_preprocessed",
        output_dir=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261209_224403_512537_f4eacaca\frames_up1",
        scroll_type= "down",
        match_threshold=0.80,
        search_top_ratio=0.05,
        search_bottom_ratio=0.92,
        top_threshold=0.25,
        movement_tolerance_px=5,
        chat_top_ratio=0.08,
        debug=True,
    )

    for path in keyframes:
        print(path)
