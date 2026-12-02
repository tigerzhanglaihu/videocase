"""Filter a screenshot folder into conservative chat-scroll keyframes."""

from __future__ import annotations

import math
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

# Allow both ``python business/chat_frame_filter.py`` and
# ``import business.chat_frame_filter`` from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, "") and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from loguru import logger

from utils.chat_frame import crop_bottom_anchor, locate_anchor, read_image, save_image
from utils.chat_recognition import observe_chat_frame_visual
from utils.chatbox import (
    find_nearest_message_box_in_image,
    find_nearest_message_boxes_in_image,
)
from utils.image_dedup import filter_similar_images
from utils.ocr_frame import is_chat_observation

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRAME_NAME_RE = re.compile(r"frame_(\d+)_(\d+(?:\.\d+)?)s$")
ANCHOR_TOP_RATIO = 0.68
ANCHOR_BOTTOM_RATIO = 0.88
SEARCH_BOTTOM_RATIO = 0.92
TOP_ANCHOR_TOP_RATIO = 0.12
TOP_ANCHOR_BOTTOM_RATIO = 0.32
BLUR_THRESHOLD = 150.0


def is_blurry(image: np.ndarray, threshold: float = BLUR_THRESHOLD) -> dict[str, bool | float]:
    """Measure whole-frame sharpness with the Laplacian variance."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {"is_blurry": score < threshold, "score": round(score, 2)}


def _frame_identity(path: Path, fallback_index: int) -> tuple[int, float]:
    """Read the capture index and timestamp encoded in a frame filename."""
    match = FRAME_NAME_RE.search(path.stem)
    if match is None:
        return fallback_index, 0.0
    return int(match.group(1)), float(match.group(2))


def _decode_saved_anchor_crop(image: np.ndarray, crop: tuple[int, int], suffix: str) -> np.ndarray:
    """Reproduce the old temporary-image encode/decode without filesystem I/O."""
    extension = suffix.lower() or ".jpg"
    if extension == ".jpeg":
        extension = ".jpg"
    success, encoded = cv2.imencode(extension, image[crop[0]:crop[1], :, :])
    if not success:
        raise RuntimeError("消息框锚点图片编码失败")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("消息框锚点图片解码失败")
    return decoded


def filter_chat_keyframes(
    input_dir: str | Path,
    output_dir: str | Path,
    match_threshold: float = 0.80,
    top_threshold: float = 0.25,
    movement_tolerance_px: float = 3.0,
    search_bottom_ratio: float = SEARCH_BOTTOM_RATIO,
) -> list[Path]:
    """Compatibility entry point for forward keyframe selection."""
    return filter_chat_keyframes_forward(
        input_dir, output_dir, match_threshold, top_threshold,
        movement_tolerance_px, search_bottom_ratio,
    )


def filter_chat_keyframes_forward(
    input_dir: str | Path,
    output_dir: str | Path,
    match_threshold: float = 0.80,
    top_threshold: float = 0.25,
    movement_tolerance_px: float = 3.0,
    search_bottom_ratio: float = SEARCH_BOTTOM_RATIO,
    *,
    _chat_frames_prevalidated: bool = False,
    _prepared_frames: dict[str, tuple[bool, tuple[int, int] | None, tuple[int, int] | None]] | None = None,
    _debug_annotations: bool = True,
) -> list[Path]:
    """Keep the closest-to-top frame while tracking one bottom-bubble anchor."""
    return _filter_chat_keyframes_directional(
        input_dir, output_dir, reverse=False,
        anchor_extractor=lambda image: crop_bottom_anchor(
            image, top_ratio=ANCHOR_TOP_RATIO, bottom_ratio=ANCHOR_BOTTOM_RATIO
        ),
        search_top_ratio=0.05,
        search_bottom_ratio=search_bottom_ratio,
        match_threshold=match_threshold, top_threshold=top_threshold,
        movement_tolerance_px=movement_tolerance_px,
        configured_search_bottom_ratio=search_bottom_ratio,
        chat_frames_prevalidated=_chat_frames_prevalidated,
        prepared_frames=_prepared_frames,
        debug_annotations=_debug_annotations,
    )


def _save_annotated(image, anchor, match, name: str, output_dir: Path) -> None:
    """Draw the located anchor rectangle and save an annotated frame copy."""
    annotated = image.copy()
    color = (0, 0, 255)
    if match.found and match.position is not None:
        height, width = anchor.shape[:2]
        x, y = match.position
        color = (0, 180, 0) if match.at_top else (0, 140, 255)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        cv2.putText(annotated, f"score={match.score:.3f} top={match.at_top}",
                    (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    else:
        cv2.putText(annotated, "anchor not found", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    save_image(annotated, output_dir / name)


def _save_annotated_edge(
    image: np.ndarray,
    anchor: np.ndarray,
    match,
    name: str,
    output_dir: Path,
    *,
    edge_name: str,
    edge_reached: bool,
) -> None:
    """Save an annotation using a direction-neutral edge label."""
    annotated = image.copy()
    color = (0, 0, 255)
    if match.position is not None:
        height, width = anchor.shape[:2]
        x, y = match.position
        color = (0, 180, 0) if match.found and edge_reached else (0, 0, 255)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        label = f"score={match.score:.3f} found={match.found} {edge_name}={edge_reached}"
        cv2.putText(annotated, label,
                    (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    else:
        cv2.putText(annotated, "anchor not found", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    save_image(annotated, output_dir / name)


def _save_anchor_comparison(
    image: np.ndarray,
    anchor: np.ndarray,
    match,
    name: str,
    output_dir: Path,
    *,
    anchor_name: str | None,
    match_threshold: float,
) -> None:
    """Save one annotated candidate frame with its anchor match location."""
    if match.position is None:
        return
    x, y = match.position
    height, width = anchor.shape[:2]
    canvas = image.copy()
    color = (0, 180, 0) if match.found else (0, 0, 255)
    cv2.rectangle(canvas, (x, y), (x + width, y + height), color, 3)
    cv2.putText(canvas, f"anchor: {anchor_name or 'unknown'}",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    score = "none" if match.score is None else f"{match.score:.6f}"
    cv2.putText(canvas, f"candidate: {name} score={score} threshold={match_threshold:.3f} found={match.found}",
                (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    save_image(canvas, output_dir / f"{Path(name).stem}.compare.jpg")


def filter_chat_keyframes_reverse(
    input_dir: str | Path,
    output_dir: str | Path,
    match_threshold: float = 0.80,
    top_threshold: float = 0.25,
    movement_tolerance_px: float = 3.0,
    search_bottom_ratio: float = SEARCH_BOTTOM_RATIO,
    *,
    _chat_frames_prevalidated: bool = False,
    _prepared_frames: dict[str, tuple[bool, tuple[int, int] | None, tuple[int, int] | None]] | None = None,
    _debug_annotations: bool = True,
) -> list[Path]:
    """Keep the closest-to-bottom frame while tracking one top-bubble anchor."""
    return _filter_chat_keyframes_directional(
        input_dir, output_dir, reverse=True,
        anchor_extractor=_crop_top_anchor,
        search_top_ratio=0.05,
        search_bottom_ratio=search_bottom_ratio,
        match_threshold=match_threshold, top_threshold=top_threshold,
        movement_tolerance_px=movement_tolerance_px,
        configured_search_bottom_ratio=search_bottom_ratio,
        chat_frames_prevalidated=_chat_frames_prevalidated,
        prepared_frames=_prepared_frames,
        debug_annotations=_debug_annotations,
    )


def _filter_chat_keyframes_directional(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    reverse: bool,
    anchor_extractor: Callable[[np.ndarray], np.ndarray],
    search_top_ratio: float,
    search_bottom_ratio: float,
    match_threshold: float,
    top_threshold: float,
    movement_tolerance_px: float,
    configured_search_bottom_ratio: float,
    chat_frames_prevalidated: bool = False,
    prepared_frames: dict[str, tuple[bool, tuple[int, int] | None, tuple[int, int] | None]] | None = None,
    debug_annotations: bool = True,
) -> list[Path]:
    """Run the symmetric anchor/candidate state machine for one direction.

    Each frame is checked for blur and, unless already prevalidated, chat
    content. Prepared-frame metadata avoids repeating those checks. Dropped
    frames do not touch the anchor or pending candidate.

    ``anchor_extractor`` remains in the private helper signature for callers
    using the previous helper contract; message-box crops are now provided by
    ``find_nearest_message_box`` so the same edge detection is used both ways.
    """
    target_dir, images = _prepare_filter(input_dir, output_dir)
    _validate_filter_parameters(match_threshold, top_threshold, movement_tolerance_px,
                                configured_search_bottom_ratio)
    if reverse:
        images.reverse()
    if prepared_frames is not None:
        images = [image for image in images if image.name in prepared_frames]

    keyframes: list[Path] = []
    anchor: np.ndarray | None = None
    anchor_name: str | None = None
    candidate: tuple[Path, int] | None = None
    edge_name = "bottom" if reverse else "top"
    find_type = "top" if reverse else "bottom"
    annotated_dir = target_dir / "annotated"
    if debug_annotations:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    for order_index, image_path in enumerate(images):
        try:
            current = read_image(image_path)
        except ValueError:
            if candidate is not None:
                _copy_frame(candidate[0], target_dir, keyframes)
                candidate = None
            anchor, anchor_name = None, None
            continue

        if prepared_frames is None:
            blur = is_blurry(current)
            is_frame_blurry = bool(blur["is_blurry"])
            frame_anchor = None
        else:
            is_frame_blurry, bottom_crop, top_crop = prepared_frames[image_path.name]
            crop = top_crop if reverse else bottom_crop
            frame_anchor = (
                None if crop is None else
                _decode_saved_anchor_crop(current, crop, image_path.suffix)
            )
            if debug_annotations:
                logger.debug(
                    "[{}] frame={} prepared_blurry={} bottom_crop={} top_crop={} selected_anchor_crop={} selected_anchor_size={}",
                    "reverse" if reverse else "forward", image_path.name,
                    is_frame_blurry, bottom_crop, top_crop, crop,
                    None if frame_anchor is None else (frame_anchor.shape[1], frame_anchor.shape[0]),
                )
        if is_frame_blurry:
            blur_score = blur["score"] if prepared_frames is None else "cached"
            logger.info("[{}] frame={} blurry=True score={} decision=drop",
                        "reverse" if reverse else "forward", image_path.name,
                        blur_score)
            continue

        if not chat_frames_prevalidated:
            frame_index, timestamp = _frame_identity(image_path, order_index)
            observation = observe_chat_frame_visual(current, frame_index, timestamp)
            if not is_chat_observation(observation, current.shape, source=image_path.name):
                logger.info("[{}] frame={} chat=False messages={} decision=drop",
                            "reverse" if reverse else "forward", image_path.name,
                            len(observation.get("messages", [])))
                # Non-chat UI carries no anchor evidence; keep the anchor and
                # candidate so a false negative cannot split the segment.
                continue

        if prepared_frames is None:
            detection = find_nearest_message_box_in_image(current, find_type)
            if detection is None:
                if candidate is not None:
                    _copy_frame(candidate[0], target_dir, keyframes)
                    candidate = None
                anchor, anchor_name = None, None
                continue
            crop = (detection["box"][1], detection["box"][3])
            frame_anchor = _decode_saved_anchor_crop(current, crop, image_path.suffix)
        elif frame_anchor is None:
            if debug_annotations:
                logger.debug(
                    "[{}] frame={} selected_anchor_missing=True selected_edge={} previous_anchor={} decision=reset_segment",
                    "reverse" if reverse else "forward", image_path.name,
                    find_type, anchor_name,
                )
            if candidate is not None:
                _copy_frame(candidate[0], target_dir, keyframes)
                candidate = None
            anchor, anchor_name = None, None
            continue

        if anchor is None:
            retain_as_first_keyframe = not keyframes
            if debug_annotations:
                logger.debug(
                    "[{}] frame={} anchor_initialized=True anchor_size={} candidate_flushed={} retained_as_first_keyframe={}",
                    "reverse" if reverse else "forward", image_path.name,
                    (frame_anchor.shape[1], frame_anchor.shape[0]),
                    candidate is not None, retain_as_first_keyframe,
                )
            if retain_as_first_keyframe:
                _copy_frame(image_path, target_dir, keyframes)
            anchor, anchor_name = frame_anchor, image_path.name
            continue

        match = locate_anchor(
            anchor,
            current,
            match_threshold=match_threshold,
            top_threshold=top_threshold,
            search_top_ratio=search_top_ratio,
            search_bottom_ratio=search_bottom_ratio,
        )
        tracked_anchor_name = anchor_name
        search_y1 = int(current.shape[0] * search_top_ratio)
        search_y2 = int(current.shape[0] * search_bottom_ratio)
        edge_boundary = int(
            current.shape[0] * (1.0 - top_threshold)
        )
        edge_reached = (
            match.found
            and match.position is not None
            and (
                match.position[1] + anchor.shape[0] >= edge_boundary
                if reverse else match.at_top
            )
        )
        if debug_annotations:
            logger.debug(
                "[{}] match frame={} anchor={} image_size={} anchor_size={} search_y=[{}, {}) search_ratio=[{}, {}) threshold={} score={} position={} found={} edge={} edge_reached={} edge_boundary_y={} at_top={}",
                "reverse" if reverse else "forward", image_path.name,
                tracked_anchor_name,
                (current.shape[1], current.shape[0]),
                (anchor.shape[1], anchor.shape[0]),
                search_y1, search_y2, search_top_ratio, search_bottom_ratio,
                match_threshold,
                None if match.score is None else round(match.score, 6),
                match.position, match.found, edge_name,
                edge_reached if match.found else None,
                edge_boundary if reverse else int(current.shape[0] * top_threshold),
                match.at_top,
            )
            _save_anchor_comparison(
                current, anchor, match, image_path.name, annotated_dir,
                anchor_name=tracked_anchor_name,
                match_threshold=match_threshold,
            )
        if not match.found:
            if candidate is not None:
                _copy_frame(candidate[0], target_dir, keyframes)
                candidate = None
            logger.info(
                "[{}] target={} anchor={} found=False score={} position={} decision=reanchor_without_keep",
                "reverse" if reverse else "forward", image_path.name,
                tracked_anchor_name,
                None if match.score is None else round(match.score, 3), match.position,
            )
            if debug_annotations:
                _save_annotated_edge(
                    current, anchor, match, image_path.name, annotated_dir,
                    edge_name=edge_name, edge_reached=False,
                )
            anchor, anchor_name = frame_anchor, image_path.name
            continue

        position_y = match.position[1] if match.position is not None else 0
        if not edge_reached:
            if candidate is not None:
                _copy_frame(candidate[0], target_dir, keyframes)
                candidate = None
                if debug_annotations:
                    _save_annotated_edge(
                        current, anchor, match, image_path.name, annotated_dir,
                        edge_name=edge_name, edge_reached=False,
                    )
                anchor, anchor_name = frame_anchor, image_path.name
                decision = f"keep_closest_{edge_name}_reanchor"
            else:
                decision = "skip"
                if debug_annotations:
                    _save_annotated_edge(
                        current, anchor, match, image_path.name, annotated_dir,
                        edge_name=edge_name, edge_reached=False,
                    )
            logger.info(
                "[{}] target={} anchor={} found=True score={} position={} {}=False decision={}",
                "reverse" if reverse else "forward", image_path.name,
                tracked_anchor_name,
                None if match.score is None else round(match.score, 3),
                match.position, f"at_{edge_name}", decision,
            )
            continue

        is_closer = candidate is None or (
            position_y > candidate[1] if reverse else position_y < candidate[1]
        )
        if is_closer:
            candidate = (image_path, position_y)
            decision = f"track_closest_{edge_name}"
        else:
            _copy_frame(candidate[0], target_dir, keyframes)
            candidate = None
            if debug_annotations:
                _save_annotated_edge(
                    current, anchor, match, image_path.name, annotated_dir,
                    edge_name=edge_name, edge_reached=True,
                )
            anchor, anchor_name = frame_anchor, image_path.name
            decision = f"keep_closest_{edge_name}_reanchor"
        logger.info(
            "[{}] target={} anchor={} found=True score={} position={} {}=True decision={}",
            "reverse" if reverse else "forward", image_path.name,
            tracked_anchor_name,
            None if match.score is None else round(match.score, 3),
            match.position, f"at_{edge_name}", decision,
        )
        if debug_annotations and candidate is not None:
            _save_annotated_edge(
                current, anchor, match, image_path.name, annotated_dir,
                edge_name=edge_name, edge_reached=True,
            )

    if candidate is not None:
        _copy_frame(candidate[0], target_dir, keyframes)


    return sorted(keyframes, key=lambda path: _natural_sort_key(path.name))


def _prepare_filter(
    input_dir: str | Path,
    output_dir: str | Path,
) -> tuple[Path, list[Path]]:
    """Validate input/output folders and return naturally sorted image paths."""
    source_dir = Path(input_dir).expanduser().resolve()
    target_dir = Path(output_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{source_dir}")
    if target_dir == source_dir or source_dir in target_dir.parents:
        raise ValueError("输出目录不能与输入目录相同，也不能位于输入目录中")
    images = sorted(
        (path for path in source_dir.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: _natural_sort_key(path.name),
    )
    if not images:
        raise ValueError(f"目录中没有图片：{source_dir}")

    target_dir.mkdir(parents=True, exist_ok=True)
    if any(target_dir.iterdir()):
        raise FileExistsError(f"输出目录必须为空：{target_dir}")

    return target_dir, images


def _validate_filter_parameters(
    match_threshold: float,
    top_threshold: float,
    movement_tolerance_px: float,
    search_bottom_ratio: float,
) -> None:
    if not 0.0 < match_threshold <= 1.0:
        raise ValueError("match_threshold 必须在 (0, 1] 范围内")
    if not 0.0 <= top_threshold <= 1.0:
        raise ValueError("top_threshold 必须在 [0, 1] 范围内")
    if not math.isfinite(movement_tolerance_px) or movement_tolerance_px < 0:
        raise ValueError("movement_tolerance_px 不能小于 0")
    if not 0.05 < search_bottom_ratio <= 1.0:
        raise ValueError("search_bottom_ratio 必须在 (0.05, 1] 范围内")


def _crop_top_anchor(image: np.ndarray) -> np.ndarray:
    return crop_bottom_anchor(
        image,
        top_ratio=TOP_ANCHOR_TOP_RATIO,
        bottom_ratio=TOP_ANCHOR_BOTTOM_RATIO,
    )


def merge_bidirectional_keyframes(
    forward_dir: str | Path,
    reverse_dir: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Merge top-level frame images from forward and reverse output folders.

    Subdirectories such as ``annotated`` are intentionally ignored. Duplicate
    basenames are copied once, and the final folder is ordered by frame name.
    """
    forward = Path(forward_dir).expanduser().resolve()
    reverse = Path(reverse_dir).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if not forward.is_dir() or not reverse.is_dir():
        raise NotADirectoryError("正序和反序结果目录都必须存在")
    if target in {forward, reverse} or forward in target.parents or reverse in target.parents:
        raise ValueError("并集输出目录不能是输入目录或位于输入目录中")
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"输出目录必须为空：{target}")
    selected: dict[str, Path] = {}
    for folder in (forward, reverse):
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                selected.setdefault(path.name.casefold(), path)
    ordered = sorted(selected.values(), key=lambda path: _natural_sort_key(path.name))
    return [_copy_frame(path, target, []) for path in ordered]


def filter_chat_keyframes_bidirectional(
    input_dir: str | Path,
    final_dir: str | Path,
    *,
    debug: bool = False,
    scroll_type: Literal["forward", "reverse", "all"] = "all",
) -> list[Path]:
    """Filter non-chat frames once and select keyframes in requested directions.

    The source frames are never modified. The final directory must be empty or
    not exist. ``scroll_type`` can select ``forward``, ``reverse``, or ``all``.
    When ``debug`` is true, directional results are saved to sibling directories
    for the directions that run; otherwise intermediate files are temporary.
    """
    if scroll_type not in {"forward", "reverse", "all"}:
        raise ValueError("scroll_type 必须是 'forward'、'reverse' 或 'all'")

    run_forward = scroll_type in {"forward", "all"}
    run_reverse = scroll_type in {"reverse", "all"}
    source_dir = Path(input_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{source_dir}")

    final_output = Path(final_dir).expanduser().resolve()
    forward_output = final_output.with_name(f"{final_output.name}_forward")
    reverse_output = final_output.with_name(f"{final_output.name}_reverse")
    output_dirs = [final_output]
    if debug:
        if run_forward:
            output_dirs.append(forward_output)
        if run_reverse:
            output_dirs.append(reverse_output)
    for output in output_dirs:
        if output == source_dir or source_dir in output.parents:
            raise ValueError("输出目录不能与输入目录相同，也不能位于输入目录中")
    for output in output_dirs:
        if output.exists():
            if not output.is_dir():
                raise NotADirectoryError(f"输出路径不是目录：{output}")
            if any(output.iterdir()):
                raise FileExistsError(f"输出目录必须为空：{output}")
    for output in output_dirs:
        output.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        work_dir = Path(stack.enter_context(
            tempfile.TemporaryDirectory(prefix="chat_keyframes_")
        ))
        deduplicated_dir = work_dir / "deduplicated"
        deduplication = filter_similar_images(
            source_dir, deduplicated_dir, similarity_threshold=0.95, debug=debug
        )
        images = sorted(
            (path for path in deduplicated_dir.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: _natural_sort_key(path.name),
        )
        if not images:
            raise ValueError(f"目录中没有图片：{source_dir}")

        prepared_frames: dict[str, tuple[bool, tuple[int, int] | None, tuple[int, int] | None]] = {}
        for order_index, image_path in enumerate(images):
            try:
                image = read_image(image_path)
            except ValueError:
                logger.warning("frame={} unreadable=True decision=drop", image_path.name)
                continue

            frame_index, timestamp = _frame_identity(image_path, order_index)
            observation = observe_chat_frame_visual(image, frame_index, timestamp)
            if not is_chat_observation(observation, image.shape, source=image_path.name):
                logger.info("frame={} chat=False messages={} decision=drop",
                            image_path.name, len(observation.get("messages", [])))
                continue
            blur = is_blurry(image)
            if blur["is_blurry"]:
                prepared_frames[image_path.name] = (True, None, None)
                continue
            detections = find_nearest_message_boxes_in_image(image)
            bottom_detection = detections["bottom"]
            top_detection = detections["top"]
            bottom_crop = None if bottom_detection is None else (
                bottom_detection["box"][1], bottom_detection["box"][3]
            )
            top_crop = None if top_detection is None else (
                top_detection["box"][1], top_detection["box"][3]
            )
            prepared_frames[image_path.name] = (False, bottom_crop, top_crop)

        if not prepared_frames:
            raise ValueError(f"没有识别到聊天帧：{source_dir}")

        if not debug:
            if run_forward:
                forward_output = work_dir / "forward"
                forward_output.mkdir()
            if run_reverse:
                reverse_output = work_dir / "reverse"
                reverse_output.mkdir()

        if debug:
            logger.debug(
                "[chat_keyframes] source={} deduplicated_frames={} removed_duplicates={} prevalidated_frames={} scroll_type={} debug_annotations=True",
                source_dir, deduplication["kept"], deduplication["removed"],
                len(prepared_frames), scroll_type,
            )

        forward: list[Path] = []
        reverse: list[Path] = []
        if run_forward:
            forward = filter_chat_keyframes_forward(
                deduplicated_dir, forward_output, _chat_frames_prevalidated=True,
                _prepared_frames=prepared_frames,
                _debug_annotations=debug,
            )
        if run_reverse:
            reverse = filter_chat_keyframes_reverse(
                deduplicated_dir, reverse_output, _chat_frames_prevalidated=True,
                _prepared_frames=prepared_frames,
                _debug_annotations=debug,
            )
        if scroll_type == "all":
            merged = merge_bidirectional_keyframes(
                forward_output, reverse_output, final_output
            )
        else:
            directional_result = forward if run_forward else reverse
            merged = []
            for path in directional_result:
                _copy_frame(path, final_output, merged)

    return merged


def _try_crop_anchor(image_path: Path) -> tuple[np.ndarray, int] | None:
    try:
        image = read_image(image_path)
        anchor = crop_bottom_anchor(
            image,
            top_ratio=ANCHOR_TOP_RATIO,
            bottom_ratio=ANCHOR_BOTTOM_RATIO,
        )
        return anchor, int(image.shape[0] * ANCHOR_TOP_RATIO)
    except ValueError:
        return None


def _copy_frame(image_path: Path, output_dir: Path, keyframes: list[Path]) -> Path:
    output_path = output_dir / image_path.name
    shutil.copy2(image_path, output_path)
    keyframes.append(output_path)
    return output_path


def _natural_sort_key(value: str) -> tuple[tuple[int, object], ...]:
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", value)
    )



if __name__ == "__main__":
    input_dir = Path(
        r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261123_210223_395528_7f298a86\frames"
    )
    final_dir = Path(r"F:\video_ocr\artifacts\keyframes_final111")

    merged = filter_chat_keyframes_bidirectional(input_dir, final_dir, scroll_type='all',debug=True)
    print(f"merged={len(merged)}")
    print(f"final_dir={final_dir}")

