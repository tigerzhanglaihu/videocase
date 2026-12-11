"""Merge one directional chat-keyframe directory into continuous long images.

Direction semantics (deliberately only two values):

``down``
    The accumulated image grows downwards.  The canvas bottom edge is matched
    against the incoming frame top edge, then the frame is appended below.
``up``
    The accumulated image grows upwards.  The canvas top edge is matched
    against the incoming frame bottom edge, then the frame is prepended above.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from loguru import logger
from utils.frame_sort import frame_file_sort_key

Direction = Literal["up", "down"]
_DIRECTIONS: tuple[Direction, ...] = ("up", "down")

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_OUTPUT_IMAGE_PATTERN = re.compile(r"merged_long_\d+\.jpg\Z")

# Fixed UI bar detection.
_STATIC_ROW_STD = 3.5
_MIN_BAR_RATIO = 0.02
_MIN_BAR_CHANGE_RATIO = 0.03
_TOP_BAR_SCAN_RATIO = 0.18
_BOTTOM_BAR_SCAN_RATIO = 0.20
_DEFAULT_TOP_BAR_RATIO = 0.09
_DEFAULT_BOTTOM_BAR_RATIO = 0.08

# Adjacent-frame overlap matching.
_EDGE_MARGIN_RATIO = 0.10
_MIN_OVERLAP_RATIO = 0.08
_TEMPLATE_HEIGHT_RATIOS = (0.08, 0.12, 0.18)
_MIN_TEMPLATE_HEIGHT = 48
_TEMPLATE_SCORE_THRESHOLD = 0.78
_OVERLAP_SCORE_THRESHOLD = 0.60
_SEAM_PREFERENCE_PX = 10
_MIN_TEMPLATE_STD = 2.0

# Near-duplicate adjacent frames (static video / re-extracted keyframe).
_DUPLICATE_THUMB_SIZE = (160, 280)
_DUPLICATE_DIFF_THRESHOLD = 1.5

# OpenCV's JPEG encoder rejects more rows than this.
_JPEG_MAX_ROWS = 65500


def _log(debug: bool, event: str, **fields: Any) -> None:
    if debug:
        details = " ".join(f"{key}={value!r}" for key, value in fields.items())
        logger.debug("[merge_chat_images] {}{}", event, f" {details}" if details else "")


def _read_frames(
    folder: Path, *, debug: bool = False, allow_variable_height: bool = False
) -> list[tuple[str, np.ndarray]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"关键帧目录不存在: {folder}")
    paths = sorted(
        (item for item in folder.iterdir()
         if item.is_file()
         and item.suffix.lower() in _IMAGE_SUFFIXES
         and not re.search(r"_debug(?:_debug)*$", item.stem, re.IGNORECASE)),
        key=frame_file_sort_key,
    )
    loaded: list[tuple[str, np.ndarray]] = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            _log(debug, "unreadable_image", path=str(path))
            continue
        loaded.append((path.name, image))
    if not loaded:
        raise FileNotFoundError(f"目录中没有可读取的图片: {folder}")

    # Raw screenshots should share dimensions. Already-merged segments may
    # have different heights, but still need a consistent width.
    size_counts: dict[tuple[int, int], int] = {}
    for _, image in loaded:
        size = (0, image.shape[1]) if allow_variable_height else image.shape[:2]
        size_counts[size] = size_counts.get(size, 0) + 1
    frame_size = max(size_counts, key=lambda size: (size_counts[size], size[0] * size[1]))

    frames: list[tuple[str, np.ndarray]] = []
    for name, image in loaded:
        size = (0, image.shape[1]) if allow_variable_height else image.shape[:2]
        if size != frame_size:
            _log(debug, "skip_size_mismatch", frame=name,
                 size=image.shape[:2], expected=frame_size,
                 allow_variable_height=allow_variable_height)
            continue
        frames.append((name, image))
    return frames


def _body_bounds(frames: list[tuple[str, np.ndarray]]) -> tuple[int, int]:
    """Estimate fixed top/bottom UI bars so they do not dominate overlap matching."""
    height, width = frames[0][1].shape[:2]
    default_top = int(height * _DEFAULT_TOP_BAR_RATIO)
    default_bottom = int(height * _DEFAULT_BOTTOM_BAR_RATIO)

    # With fewer than two samples every row has zero temporal variance.  The bar
    # scan would then run to its limits and crop 18% + 20% of the picture, so
    # fall back to the documented default bar heights instead.
    if len(frames) < 2:
        return default_top, default_bottom

    sample_indices = np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int)
    gray_stack = np.stack(
        [cv2.cvtColor(frames[index][1], cv2.COLOR_BGR2GRAY) for index in sample_indices]
    )
    margin = max(1, int(width * 0.05))
    region = gray_stack[:, :, margin:width - margin] if width > 2 * margin + 1 else gray_stack
    row_std = np.std(region, axis=0).mean(axis=1)

    # Every row is static across all samples: the folder holds one repeated
    # picture, not a scrolling chat.  Do not trust the scan.
    if row_std.size == 0 or float(row_std.max()) < _STATIC_ROW_STD:
        return default_top, default_bottom

    min_bar = max(1, int(height * _MIN_BAR_RATIO))
    min_change = int(height * _MIN_BAR_CHANGE_RATIO)

    top_limit = max(1, int(height * _TOP_BAR_SCAN_RATIO))
    top = 0
    for row in range(top_limit):
        if row_std[row] < _STATIC_ROW_STD:
            top = row + 1
        elif top >= min_change:
            break
    # Reaching the scan limit means "never found the end of the bar", not "the
    # bar is 18% tall"; the fallback threshold must therefore use >=.
    if top >= top_limit or top < min_bar:
        top = default_top

    bottom_limit = max(1, int(height * _BOTTOM_BAR_SCAN_RATIO))
    bottom = 0
    for row in range(height - 1, max(-1, height - 1 - bottom_limit), -1):
        if row_std[row] < _STATIC_ROW_STD:
            bottom = height - row
        elif bottom >= min_change:
            break
    if bottom >= bottom_limit or bottom < min_bar:
        bottom = default_bottom

    if top + bottom >= height:
        return default_top, default_bottom
    return top, bottom


def _thumb_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, _DUPLICATE_THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)


def _thumb_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.abs(left - right).mean())


def _edge_strip(canvas_height: int, direction: Direction, strip_height: int) -> tuple[int, int]:
    """Return the template rows flush against the canvas edge used for matching."""
    strip_height = max(1, min(strip_height, canvas_height))
    start = canvas_height - strip_height if direction == "down" else 0
    return start, start + strip_height


def _overlap_score(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape or left.size == 0:
        return 0.0
    margin = max(1, int(left.shape[1] * 0.10))
    a = cv2.cvtColor(left[:, margin:-margin], cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(right[:, margin:-margin], cv2.COLOR_BGR2GRAY).astype(np.float32)
    pixel_similarity = max(0.0, 1.0 - float(np.abs(a - b).mean()) / 255.0)

    edge_a = cv2.Canny(a.astype(np.uint8), 60, 150) > 0
    edge_b = cv2.Canny(b.astype(np.uint8), 60, 150) > 0
    union = int(np.logical_or(edge_a, edge_b).sum())
    edge_iou = float(np.logical_and(edge_a, edge_b).sum() / union) if union else 1.0
    return 0.55 * pixel_similarity + 0.45 * edge_iou


def _safe_debug_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem)[:80] or "frame"


def _fit_debug_panel(image: np.ndarray, label: str, width: int = 360,
                     height: int = 520) -> np.ndarray:
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.putText(panel, label[:48], (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (20, 20, 20), 1, cv2.LINE_AA)
    available_h = height - 34
    scale = min(width / image.shape[1], available_h / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    x = (width - resized.shape[1]) // 2
    y = 30 + (available_h - resized.shape[0]) // 2
    panel[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return panel


def _save_match_visualization(
    debug_dir: Path | None,
    *,
    frame_name: str,
    step: int,
    segment_index: int,
    direction: Direction,
    canvas: np.ndarray,
    frame: np.ndarray,
    template: np.ndarray,
    strip_start: int,
    match_y: int,
    template_score: float,
    margin: int,
    status: str,
) -> str | None:
    if debug_dir is None:
        return None

    template_h = template.shape[0]
    if match_y < 0 or match_y + template_h > frame.shape[0]:
        return None

    accepted = status.startswith("FOUND AND ACCEPTED")
    candidate_color = (0, 210, 0) if accepted else (
        (0, 165, 255) if not status.startswith("NOT FOUND") else (0, 0, 255)
    )

    # Show one full chat viewport from each image. For a growing canvas, keep
    # the viewport adjacent to the edge used for matching.
    canvas_context_start = max(0, canvas.shape[0] - frame.shape[0]) if direction == "down" else 0
    canvas_context = canvas[canvas_context_start : canvas_context_start + frame.shape[0]].copy()
    frame_context = frame.copy()
    template_box_y = strip_start - canvas_context_start
    cv2.rectangle(canvas_context, (margin, template_box_y),
                  (frame.shape[1] - margin - 1, template_box_y + template_h - 1),
                  (255, 80, 0), 4)
    cv2.rectangle(frame_context, (margin, match_y),
                  (frame.shape[1] - margin - 1, match_y + template_h - 1),
                  candidate_color, 4)

    anchor_label = "BOTTOM ANCHOR BOX" if direction == "down" else "TOP ANCHOR BOX"
    cv2.putText(canvas_context, anchor_label, (8, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 80, 0), 2, cv2.LINE_AA)
    cv2.putText(frame_context, f"{status} score={template_score:.3f}", (8, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, candidate_color, 2, cv2.LINE_AA)

    panels = [
        _fit_debug_panel(canvas_context, "Previous image: selected bottom/top box"),
        _fit_debug_panel(frame_context, "Next image: candidate top/bottom box"),
    ]
    separator = np.full((panels[0].shape[0], 10, 3), 40, dtype=np.uint8)
    visualization = np.hstack((panels[0], separator, panels[1]))

    filename = (
        f"match_{step:04d}_seg{segment_index:03d}_{direction}_"
        f"{_safe_debug_stem(frame_name)}.jpg"
    )
    target = debug_dir / filename
    if not cv2.imwrite(str(target), visualization):
        logger.warning("[merge_chat_images] debug_visualization_write_failed path={}", target)
        return None
    return str(target)


def _save_stitch_preview(
    debug_dir: Path | None,
    *,
    frame_name: str,
    step: int,
    segment_index: int,
    direction: Direction,
    stitched: np.ndarray,
    seam_y: int,
    context_height: int,
) -> str | None:
    if debug_dir is None:
        return None
    start = max(0, seam_y - context_height // 2)
    end = min(stitched.shape[0], seam_y + context_height // 2)
    preview = stitched[start:end].copy()
    local_seam = seam_y - start
    cv2.line(preview, (0, local_seam), (preview.shape[1] - 1, local_seam),
             (0, 0, 255), 3)
    cv2.putText(preview, f"{direction} seam y={seam_y}", (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
    target = debug_dir / (
        f"stitch_{step:04d}_seg{segment_index:03d}_{direction}_"
        f"{_safe_debug_stem(frame_name)}.jpg"
    )
    if not cv2.imwrite(str(target), preview):
        logger.warning("[merge_chat_images] stitch_preview_write_failed path={}", target)
        return None
    return str(target)


def _find_overlap(
    canvas: np.ndarray,
    frame: np.ndarray,
    direction: Direction,
    *,
    debug: bool,
    debug_dir: Path | None,
    debug_step: int,
    frame_name: str,
    segment_index: int,
) -> tuple[int, int, float] | None:
    """Find a validated adjacent-frame overlap and return the splice positions.

    The template is taken flush against the canvas edge that takes part in the
    overlap (bottom for ``down``, top for ``up``).  Anchoring it there matters:
    the overlap height is unknown before matching, and only a strip touching the
    edge is guaranteed to be inside the overlap for every valid overlap height.
    The search then covers the whole incoming frame, so overlaps from
    ``min_overlap`` up to 100% of the frame stay reachable.
    """
    frame_h, frame_w = frame.shape[:2]
    canvas_h = canvas.shape[0]
    if canvas.shape[1] != frame_w or frame_h < 8 or canvas_h < 8:
        _log(debug, "match_skipped", frame=frame_name, segment=segment_index,
             reason="incompatible_dimensions", canvas_size=canvas.shape[:2],
             frame_size=frame.shape[:2])
        return None

    margin = max(1, int(frame_w * _EDGE_MARGIN_RATIO))
    if frame_w - 2 * margin < 8:
        margin = max(1, (frame_w - 8) // 2)
    inner = frame[:, margin : frame_w - margin]
    if inner.size == 0:
        _log(debug, "match_skipped", frame=frame_name, segment=segment_index,
             reason="empty_search_region", frame_size=frame.shape[:2])
        return None

    min_overlap = max(_MIN_TEMPLATE_HEIGHT, int(frame_h * _MIN_OVERLAP_RATIO))
    max_overlap = min(frame_h, canvas_h)
    if min_overlap > max_overlap:
        _log(debug, "match_skipped", frame=frame_name, segment=segment_index,
             reason="frame_too_short", frame_size=frame.shape[:2],
             min_overlap=min_overlap, max_overlap=max_overlap)
        return None

    attempts: list[dict[str, Any]] = []
    template_heights = sorted(
        {max(_MIN_TEMPLATE_HEIGHT, int(frame_h * ratio)) for ratio in _TEMPLATE_HEIGHT_RATIOS}
    )
    for template_height in template_heights:
        if template_height > max_overlap:
            continue
        ratio = template_height / frame_h
        strip_start, strip_end = _edge_strip(canvas_h, direction, template_height)
        template = canvas[strip_start:strip_end, margin : frame_w - margin]
        if template.size == 0 or template.shape[0] > inner.shape[0]:
            _log(debug, "match_scale_skipped", frame=frame_name, segment=segment_index,
                 direction=direction, template_ratio=round(ratio, 4),
                 template_size=template.shape[:2], search_size=inner.shape[:2],
                 reason="template_out_of_range")
            continue
        if float(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY).std()) < _MIN_TEMPLATE_STD:
            # A flat strip cannot localise anything: it would match every blank
            # area and invent an overlap.  Skip it rather than trust the score.
            _log(debug, "match_scale_skipped", frame=frame_name, segment=segment_index,
                 direction=direction, template_ratio=round(ratio, 4),
                 template_size=template.shape[:2], reason="uniform_template")
            continue

        match_map = cv2.matchTemplate(inner, template, cv2.TM_CCOEFF_NORMED)
        _, raw_score, _, location = cv2.minMaxLoc(match_map)
        match_y = int(location[1])
        frame_origin = strip_start - match_y

        if direction == "down":
            # Canvas row where the frame's row 0 lands.
            overlap_height = canvas_h - frame_origin
            geometry_valid = (
                0 <= frame_origin < canvas_h
                and min_overlap <= overlap_height <= max_overlap
            )
            pair_score = (
                _overlap_score(canvas[canvas_h - overlap_height:], frame[:overlap_height])
                if geometry_valid else -1.0
            )
            frame_start = 0
        else:
            # Frame row that lines up with the canvas's row 0.
            frame_start = -frame_origin
            overlap_height = frame_h - frame_start
            geometry_valid = (
                frame_start >= 0
                and min_overlap <= overlap_height <= max_overlap
            )
            pair_score = (
                _overlap_score(canvas[:overlap_height], frame[frame_h - overlap_height:])
                if geometry_valid else -1.0
            )

        attempt = {
            "ratio": round(ratio, 4),
            "template_height": template_height,
            "strip_start": strip_start,
            "strip_end": strip_end,
            "template": template,
            "template_score": float(raw_score),
            "match_y": match_y,
            "frame_origin": frame_origin,
            "frame_start": frame_start,
            "overlap_height": overlap_height,
            "geometry_valid": geometry_valid,
            "overlap_score": pair_score,
        }
        attempts.append(attempt)
        _log(debug, "match_scale_result", frame=frame_name, segment=segment_index,
             direction=direction, template_ratio=round(ratio, 4),
             template_box=(margin, strip_start, frame_w - margin, strip_end),
             candidate_y=(match_y, match_y + template.shape[0]),
             template_score=round(float(raw_score), 4),
             overlap_height=overlap_height, geometry_valid=geometry_valid,
             overlap_score=round(pair_score, 4) if pair_score >= 0 else None)

    if not attempts:
        _log(debug, "match_rejected", frame=frame_name, segment=segment_index,
             direction=direction, reason="no_usable_template")
        return None

    template_hits = [item for item in attempts if item["template_score"] >= _TEMPLATE_SCORE_THRESHOLD]
    if not template_hits:
        best = max(attempts, key=lambda item: item["template_score"])
        visualization_path = _save_match_visualization(
            debug_dir, frame_name=frame_name, step=debug_step,
            segment_index=segment_index, direction=direction, canvas=canvas,
            frame=frame, template=best["template"], strip_start=best["strip_start"],
            match_y=best["match_y"], template_score=best["template_score"],
            margin=margin, status="NOT FOUND: below template threshold",
        )
        _log(debug, "match_rejected", frame=frame_name, segment=segment_index,
             direction=direction, reason="template_score", found=False,
             best_template_score=round(best["template_score"], 4),
             threshold=_TEMPLATE_SCORE_THRESHOLD, visualization=visualization_path)
        return None

    geometrically_valid = [item for item in template_hits if item["geometry_valid"]]
    if not geometrically_valid:
        best = max(template_hits, key=lambda item: item["template_score"])
        visualization_path = _save_match_visualization(
            debug_dir, frame_name=frame_name, step=debug_step,
            segment_index=segment_index, direction=direction, canvas=canvas,
            frame=frame, template=best["template"], strip_start=best["strip_start"],
            match_y=best["match_y"], template_score=best["template_score"],
            margin=margin, status="FOUND BUT REJECTED: overlap range",
        )
        _log(debug, "match_rejected", frame=frame_name, segment=segment_index,
             direction=direction, reason="overlap_range", found=True,
             accepted=False, best_overlap=best["overlap_height"],
             allowed=(min_overlap, max_overlap), visualization=visualization_path)
        return None

    accepted = [item for item in geometrically_valid if item["overlap_score"] >= _OVERLAP_SCORE_THRESHOLD]
    if not accepted:
        best = max(geometrically_valid, key=lambda item: item["overlap_score"])
        visualization_path = _save_match_visualization(
            debug_dir, frame_name=frame_name, step=debug_step,
            segment_index=segment_index, direction=direction, canvas=canvas,
            frame=frame, template=best["template"], strip_start=best["strip_start"],
            match_y=best["match_y"], template_score=best["template_score"],
            margin=margin,
            status=f"FOUND BUT REJECTED: overlap score={best['overlap_score']:.3f}",
        )
        _log(debug, "match_rejected", frame=frame_name, segment=segment_index,
             direction=direction, reason="overlap_score", found=True,
             accepted=False, template_score=round(best["template_score"], 4),
             overlap_score=round(best["overlap_score"], 4),
             threshold=_OVERLAP_SCORE_THRESHOLD, visualization=visualization_path)
        return None

    best = max(accepted, key=lambda item: (item["overlap_score"], item["template_score"]))
    overlap_height = best["overlap_height"]
    score = best["overlap_score"]
    if direction == "down":
        frame_seam = max(0, overlap_height - _SEAM_PREFERENCE_PX)
        canvas_cut = canvas_h - _SEAM_PREFERENCE_PX
    else:
        frame_seam = min(frame_h - 1, best["frame_start"] + _SEAM_PREFERENCE_PX)
        canvas_cut = _SEAM_PREFERENCE_PX

    visualization_path = _save_match_visualization(
        debug_dir, frame_name=frame_name, step=debug_step,
        segment_index=segment_index, direction=direction, canvas=canvas,
        frame=frame, template=best["template"], strip_start=best["strip_start"],
        match_y=best["match_y"], template_score=best["template_score"], margin=margin,
        status=f"FOUND AND ACCEPTED: overlap={score:.3f}",
    )
    _log(debug, "match_accepted", frame=frame_name, segment=segment_index,
         direction=direction, template_ratio=best["ratio"],
         template_score=round(best["template_score"], 4),
         overlap_score=round(score, 4), overlap=overlap_height,
         canvas_cut=canvas_cut, frame_seam=frame_seam,
         found=True, accepted=True, visualization=visualization_path)
    return canvas_cut, frame_seam, score


def _join(canvas: np.ndarray, frame: np.ndarray, match: tuple[int, int, float],
          direction: Direction) -> np.ndarray:
    canvas_cut, frame_seam, _ = match
    if direction == "down":
        return np.vstack((canvas[:canvas_cut], frame[frame_seam:]))
    return np.vstack((frame[:frame_seam], canvas[canvas_cut:]))


def merge_chat_images(
    path: str | Path,
    type: Direction,
    merge_dir: str | Path,
    debug: bool = False,
) -> dict[str, Any]:
    """Merge a single directional keyframe folder.

    ``down`` appends a frame below the accumulated image (canvas bottom against
    frame top); ``up`` prepends a frame above it (canvas top against frame
    bottom).  Frames are visited by frame number, then timestamp, and only
    adjacent frames are compared: a pair that cannot be validated starts a new
    output segment instead of searching older segments.  Near-duplicate adjacent
    frames are skipped so a static screen never breaks the segment.
    """
    if debug:
        _log(
            debug,
            "parameters",
            path=str(path),
            type=type,
            merge_dir=str(merge_dir),
            debug_flag=debug,
        )
    if type not in _DIRECTIONS:
        raise ValueError("type 必须是 'up' 或 'down'")

    source_dir = Path(path).expanduser()
    output_dir = Path(merge_dir).expanduser()
    if output_dir.resolve() == source_dir.resolve():
        raise ValueError("merge_dir 不能与关键帧目录相同，否则下次运行会把合并结果当成关键帧")
    frames = _read_frames(source_dir, debug=debug)
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = output_dir / "debug_process"
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    direction: Direction = type
    top_bar, bottom_bar = _body_bounds(frames)
    bodies = [
        (name, image[top_bar : image.shape[0] - bottom_bar].copy())
        for name, image in frames
    ]
    if debug:
        chat_regions_dir = debug_dir / "chat_regions"
        chat_regions_dir.mkdir(parents=True, exist_ok=True)
        for frame_index, (frame_name, body) in enumerate(bodies, start=1):
            region_path = chat_regions_dir / (
                f"chat_{frame_index:04d}_{_safe_debug_stem(frame_name)}.png"
            )
            saved = cv2.imwrite(str(region_path), body)
            _log(debug, "chat_region_cropped", frame=frame_name,
                 source_crop_y=(top_bar, frames[frame_index - 1][1].shape[0] - bottom_bar),
                 chat_size=body.shape[:2], path=str(region_path), saved=saved)
    _log(debug, "merge_started", source=str(source_dir), output=str(output_dir),
         direction=direction, frame_count=len(bodies),
         fixed_bars=(top_bar, bottom_bar),
         sort_policy="frame_number_then_timestamp",
         pair_policy="adjacent_only")
    _log(debug, "frame_order", ordered_frames=[name for name, _ in bodies])

    segments: list[np.ndarray] = [bodies[0][1]]
    source_mappings: list[list[dict[str, Any]]] = [[{
        "source_file": bodies[0][0],
        "y_start": 0,
        "y_end": int(bodies[0][1].shape[0]),
        "source_y_start": top_bar,
        "source_y_end": top_bar + int(bodies[0][1].shape[0]),
    }]]
    actions: list[dict[str, Any]] = [
        {"frame": bodies[0][0], "action": "initial_segment"}
    ]
    merged_count = 0
    break_count = 0
    skipped_duplicate_count = 0
    previous_frame_name = bodies[0][0]
    previous_thumb = _thumb_gray(bodies[0][1])

    for step_idx, (frame_name, body) in enumerate(bodies[1:], start=2):
        thumb = _thumb_gray(body)
        difference = _thumb_difference(previous_thumb, thumb)
        if difference < _DUPLICATE_DIFF_THRESHOLD:
            skipped_duplicate_count += 1
            actions.append({
                "pair": [step_idx - 1, step_idx],
                "previous_frame": previous_frame_name,
                "frame": frame_name,
                "action": "skipped_duplicate",
                "difference": round(difference, 4),
            })
            _log(debug, "frame_skipped", frame=frame_name, segment=len(segments),
                 reason="duplicate_of_previous", difference=round(difference, 4),
                 threshold=_DUPLICATE_DIFF_THRESHOLD)
            previous_frame_name = frame_name
            previous_thumb = thumb
            continue
        previous_thumb = thumb

        segment_index = len(segments) - 1
        segment = segments[segment_index]
        _log(debug, "adjacent_pair_attempt", pair=(step_idx - 1, step_idx),
             previous_frame=previous_frame_name, current_frame=frame_name,
             direction=direction, segment=segment_index + 1,
             frame_size=body.shape[:2], segment_size=segment.shape[:2])
        match = _find_overlap(
            segment,
            body,
            direction,
            debug=debug,
            debug_dir=debug_dir if debug else None,
            debug_step=step_idx,
            frame_name=frame_name,
            segment_index=segment_index + 1,
        )

        if match is None:
            segments.append(body)
            source_mappings.append([{
                "source_file": frame_name,
                "y_start": 0,
                "y_end": int(body.shape[0]),
                "source_y_start": top_bar,
                "source_y_end": top_bar + int(body.shape[0]),
            }])
            break_count += 1
            actions.append({
                "pair": [step_idx - 1, step_idx],
                "previous_frame": previous_frame_name,
                "frame": frame_name,
                "action": "new_segment_no_adjacent_match",
            })
            _log(debug, "adjacent_pair_result", pair=(step_idx - 1, step_idx),
                 previous_frame=previous_frame_name, current_frame=frame_name,
                 connected=False, result="start_new_segment",
                 new_segment=len(segments), size=body.shape[:2])
            previous_frame_name = frame_name
            continue

        canvas_cut, frame_seam, _ = match
        if direction == "down":
            retained = []
            for source in source_mappings[segment_index]:
                end = min(int(source["y_end"]), canvas_cut)
                if int(source["y_start"]) < end:
                    retained.append({**source, "y_end": end})
            retained.append({
                "source_file": frame_name,
                "y_start": canvas_cut,
                "y_end": canvas_cut + int(body.shape[0]) - frame_seam,
                "source_y_start": top_bar + frame_seam,
                "source_y_end": top_bar + int(body.shape[0]),
            })
            source_mappings[segment_index] = retained
        else:
            offset = frame_seam - canvas_cut
            retained = []
            for source in source_mappings[segment_index]:
                clipped_start = max(int(source["y_start"]), canvas_cut)
                if int(source["y_end"]) <= clipped_start:
                    continue
                source_y_start = int(source.get("source_y_start", top_bar))
                retained.append({
                    **source,
                    "y_start": clipped_start + offset,
                    "y_end": int(source["y_end"]) + offset,
                    "source_y_start": source_y_start + clipped_start - int(source["y_start"]),
                })
            source_mappings[segment_index] = [{
                "source_file": frame_name,
                "y_start": 0,
                "y_end": frame_seam,
                "source_y_start": top_bar,
                "source_y_end": top_bar + frame_seam,
            }, *retained]
        segments[segment_index] = _join(segment, body, match, direction)
        merged_count += 1
        actions.append({
            "pair": [step_idx - 1, step_idx],
            "previous_frame": previous_frame_name,
            "frame": frame_name,
            "action": f"merged_{direction}",
            "segment": segment_index + 1,
            "score": round(match[2], 4),
        })
        seam_y = match[0] if direction == "down" else match[1]
        stitch_preview_path = _save_stitch_preview(
            debug_dir if debug else None,
            frame_name=frame_name,
            step=step_idx,
            segment_index=segment_index + 1,
            direction=direction,
            stitched=segments[segment_index],
            seam_y=seam_y,
            context_height=body.shape[0],
        )
        _log(debug, "frame_merged", frame=frame_name, segment=segment_index + 1,
             direction=direction, overlap_score=round(match[2], 4),
             seam_y=seam_y, result_size=segments[segment_index].shape[:2],
             stitch_preview=stitch_preview_path)
        _log(debug, "adjacent_pair_result", pair=(step_idx - 1, step_idx),
             previous_frame=previous_frame_name, current_frame=frame_name,
             connected=True, result="merged", score=round(match[2], 4))
        previous_frame_name = frame_name

    output_paths: list[str] = []
    for index, segment in enumerate(segments, start=1):
        output_path = output_dir / f"merged_long_{index:03d}.jpg"
        if segment.shape[0] > _JPEG_MAX_ROWS:
            raise OSError(
                f"合并长图高度 {segment.shape[0]}px 超过 JPEG 上限 {_JPEG_MAX_ROWS}px，"
                f"请减少单段帧数或改用其他格式: {output_path}"
            )
        if not cv2.imwrite(str(output_path), segment):
            raise OSError(f"无法写入合并长图: {output_path}")
        output_paths.append(str(output_path))
        _log(debug, "output_written", segment=index, path=str(output_path),
             size=segment.shape[:2])

    current_output_names = {Path(path).name for path in output_paths}
    stale_output_paths = sorted(
        item for item in output_dir.iterdir()
        if item.is_file()
        and _OUTPUT_IMAGE_PATTERN.fullmatch(item.name)
        and item.name not in current_output_names
    )
    for stale_path in stale_output_paths:
        stale_path.unlink()
        _log(debug, "stale_output_removed", path=str(stale_path))

    summary = {
        "source_dir": str(source_dir),
        "direction": direction,
        "sort_policy": "frame_number_then_timestamp",
        "pair_policy": "adjacent_only",
        "frame_count": len(bodies),
        "frame_order": [name for name, _ in bodies],
        "merged_frame_count": merged_count,
        "skipped_duplicate_count": skipped_duplicate_count,
        "break_count": break_count,
        "output_segments": len(segments),
        "fixed_bars": {"top": top_bar, "bottom": bottom_bar},
        "merged_images": output_paths,
        "source_mappings": [
            {"merged_image": Path(path).name, "sources": mappings}
            for path, mappings in zip(output_paths, source_mappings)
        ],
        "stale_outputs_removed": [str(path) for path in stale_output_paths],
        "steps": actions,
    }
    if debug:
        (debug_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    _log(debug, "merge_completed", direction=direction, frame_count=len(bodies),
         merged_frames=merged_count, skipped_duplicates=skipped_duplicate_count,
         breaks=break_count, output_segments=len(segments),
         merged_images=output_paths)
    return {
        "merged_images": output_paths,
        "source_mappings": summary["source_mappings"],
        "direction": direction,
        "debug_dir": str(debug_dir) if debug else None,
        "summary": summary,
    }


def _detect_bubbles_cv(image: np.ndarray) -> list[tuple[int, int, int, int, str]]:
    """Detect visible green, white, and orange message bubbles without OCR."""
    height, width = image.shape[:2]
    top, bottom = int(height * 0.12), int(height * 0.88)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = (
        ("green", cv2.inRange(hsv, np.array([35, 65, 100], np.uint8),
                               np.array([90, 255, 255], np.uint8))),
        ("white", cv2.inRange(hsv, np.array([0, 0, 242], np.uint8),
                               np.array([180, 55, 255], np.uint8))),
        ("orange", cv2.inRange(hsv, np.array([5, 35, 150], np.uint8),
                                np.array([30, 255, 255], np.uint8))),
    )
    bubbles = []
    for color, source_mask in masks:
        mask = source_mask.copy()
        mask[:top] = 0
        mask[bottom:] = 0
        if color == "white":
            mask[:, :int(width * 0.16)] = 0
            mask[:, int(width * 0.82):] = 0
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for component in range(1, count):
            x, y, box_width, box_height, area = map(int, stats[component])
            if box_width < 35 or box_height < 18 or area < 300:
                continue
            if y <= top + 1 or y + box_height >= bottom - 1:
                continue
            bubbles.append((x, y, x + box_width, y + box_height, color))
    bubbles.sort(key=lambda box: (box[1], box[0]))
    return bubbles

def _find_bubble_offset(
    canvas: np.ndarray, frame: np.ndarray, direction: Direction
) -> tuple[int, list[dict[str, Any]]] | None:
    """Match several detected bubbles by image content and consistent Y offset."""
    height = min(canvas.shape[0], frame.shape[0])
    canvas_y = max(0, canvas.shape[0] - height) if direction == "down" else 0
    canvas_view = canvas[canvas_y:canvas_y + height]
    frame_boxes = _detect_bubbles_cv(frame)
    canvas_boxes = _detect_bubbles_cv(canvas_view)
    if not frame_boxes or not canvas_boxes:
        return None

    edge_boxes = frame_boxes[:6] if direction == "down" else frame_boxes[-6:]
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    matches = []
    for x1, y1, x2, y2, color in edge_boxes:
        template = frame_gray[y1:y2, x1:x2]
        if template.size == 0 or float(template.std()) < 4.0:
            continue
        best = None
        for cx1, cy1, cx2, cy2, canvas_color in canvas_boxes:
            if color != canvas_color:
                continue
            target = cv2.cvtColor(canvas_view[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
            if target.size == 0 or float(target.std()) < 4.0:
                continue
            width_ratio = template.shape[1] / target.shape[1]
            height_ratio = template.shape[0] / target.shape[0]
            if not (0.82 <= width_ratio <= 1.22 and 0.82 <= height_ratio <= 1.22):
                continue
            if abs((x1 + x2 - cx1 - cx2) / 2) > frame.shape[1] * 0.12:
                continue
            resized = cv2.resize(
                template, (target.shape[1], target.shape[0]),
                interpolation=cv2.INTER_AREA if width_ratio > 1 else cv2.INTER_CUBIC,
            )
            score = float(cv2.matchTemplate(target, resized, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score >= 0.78 and (best is None or score > best[0]):
                best = (score, cx1, cy1, cx2, cy2)
        if best:
            score, cx1, cy1, cx2, cy2 = best
            matches.append({
                "frame_box": [x1, y1, x2, y2],
                "canvas_box": [cx1, cy1 + canvas_y, cx2, cy2 + canvas_y],
                "offset_y": cy1 + canvas_y - y1,
                "score": score,
            })

    best_group = []
    for candidate in matches:
        group = [item for item in matches
                 if abs(item["offset_y"] - candidate["offset_y"]) <= 18]
        unique = []
        for item in sorted(group, key=lambda match: match["frame_box"][1]):
            if all(abs(item["canvas_box"][1] - prior["canvas_box"][1]) >= 12
                   for prior in unique):
                unique.append(item)
        if len(unique) > len(best_group):
            best_group = unique
    if len(best_group) < 2:
        return None
    offset = int(round(float(np.median([item["offset_y"] for item in best_group]))))
    return offset, best_group


def _place_matched_frame(
    canvas: np.ndarray, frame: np.ndarray, offset_y: int, direction: Direction
) -> tuple[np.ndarray, int, int]:
    """Expand only the uncovered top/bottom rows; keep the existing overlap."""
    frame_bottom = offset_y + frame.shape[0]
    if direction == "down" and offset_y < 0:
        raise ValueError("down merge matched above the canvas")
    if direction == "up" and frame_bottom > canvas.shape[0]:
        raise ValueError("up merge matched below the canvas")
    top = min(0, offset_y)
    end = max(canvas.shape[0], frame_bottom)
    shift = -top
    result = np.zeros((end - top, canvas.shape[1], 3), dtype=canvas.dtype)
    result[shift:shift + canvas.shape[0]] = canvas
    added_top = max(0, -offset_y)
    added_bottom = max(0, frame_bottom - canvas.shape[0])
    if added_top:
        result[:added_top] = frame[:added_top]
    if added_bottom:
        result[shift + canvas.shape[0]:] = frame[canvas.shape[0] - offset_y:]
    overlap = max(0, min(canvas.shape[0], frame_bottom) - max(0, offset_y))
    return result, overlap, added_top + added_bottom



if __name__ == "__main__":
    merge_chat_images(
        path=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261210_220955_092872_ff0c34d8\frames_valid\frame_46_4.600s.png",
        type="down",
        merge_dir=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261209_213726_575288_8747b196\down_images",
        debug=True,
    )
