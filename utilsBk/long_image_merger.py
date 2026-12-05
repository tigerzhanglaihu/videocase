"""Standalone vertical screenshot merger with overlap and source-coordinate tracing."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

_VIDEO_TIME_PATTERN = re.compile(r"_(\d+(?:\.\d+)?)s(?:\.[^.]+)?$", re.IGNORECASE)
_SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_MAX_JPEG_SIDE = 65_000
_MAX_CANVAS_PIXELS = 250_000_000
_BATCH_FRAME_COUNT = 10

def read_image_unicode(path: Path) -> np.ndarray:
    """Read a BGR image from a path that may contain non-ASCII characters."""
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"无法读取图片：{path}") from exc
    if encoded.size == 0:
        raise ValueError(f"图片文件为空：{path}")
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码图片：{path}")
    return image


def save_image_unicode(image: np.ndarray, path: Path) -> None:
    """Save an image through OpenCV encoding and NumPy file output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".jpg"
    if suffix == ".jpeg":
        suffix = ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if suffix == ".jpg" else []
    success, encoded = cv2.imencode(suffix, image, params)
    if not success:
        raise RuntimeError(f"图片保存失败：{path}")
    try:
        encoded.tofile(str(path))
    except OSError as exc:
        raise RuntimeError(f"图片保存失败：{path}") from exc


def _video_time(filename: str) -> float | None:
    match = _VIDEO_TIME_PATTERN.search(filename)
    return float(match.group(1)) if match else None


def _natural_sort_key(value: str) -> tuple[tuple[int, object], ...]:
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", value)
    )


def _detect_fixed_bars(images: list[np.ndarray]) -> tuple[int, int]:
    """Estimate shared static top and bottom bars using a bounded frame sample."""
    if len(images) < 2:
        return 0, 0

    min_height = min(image.shape[0] for image in images)
    min_width = min(image.shape[1] for image in images)
    sample_indices = np.unique(np.linspace(
        0, len(images) - 1, num=min(8, len(images)), dtype=int
    ))
    sample_width = min(512, min_width)
    samples = []
    for index in sample_indices:
        gray = cv2.cvtColor(
            images[int(index)][:min_height, :min_width], cv2.COLOR_BGR2GRAY
        )
        if sample_width != min_width:
            gray = cv2.resize(
                gray,
                (sample_width, min_height),
                interpolation=cv2.INTER_AREA,
            )
        samples.append(gray.astype(np.float32))
    row_std = np.mean(np.std(np.stack(samples), axis=0), axis=1)

    top_limit = int(min_height * 0.22)
    top_changes = np.flatnonzero(row_std[:top_limit] > 6.0)
    top_bar = max(0, int(top_changes[0]) - 2) if top_changes.size else 0

    bottom_limit = int(min_height * 0.82)
    bottom_changes = np.flatnonzero(row_std[bottom_limit:] > 6.0)
    if bottom_changes.size:
        first_from_bottom = bottom_limit + int(bottom_changes[-1])
        bottom_bar = max(0, min_height - 1 - first_from_bottom - 2)
    else:
        bottom_bar = 0

    # Keep noisy detections from removing a large part of the chat content.
    max_bar = min_height // 3
    top_bar = min(top_bar, max_bar)
    bottom_bar = min(bottom_bar, max_bar, max(0, min_height - top_bar - 1))
    return top_bar, bottom_bar


def _build_foreground_mask(
    gray: np.ndarray,
    ignore_left_px: int,
    ignore_right_px: int,
) -> np.ndarray:
    """Highlight text and chat bubbles while ignoring edge controls."""
    height, width = gray.shape
    background = float(np.median(gray))
    foreground = (np.abs(gray.astype(np.float32) - background) > 12.0).astype(np.uint8)
    if ignore_left_px > 0:
        foreground[:, :ignore_left_px] = 0
    if ignore_right_px > 0:
        foreground[:, max(0, width - ignore_right_px):] = 0
    return foreground


def _refine_seam_to_whitespace(
    gray: np.ndarray,
    foreground_mask: np.ndarray,
    raw_y: int,
    min_y: int,
    max_y: int,
    radius: int = 22,
) -> int:
    """Move a proposed cut to a nearby row with little text and edge activity."""
    lo = max(min_y, raw_y - radius)
    hi = min(max_y, raw_y + radius)
    if lo >= hi:
        return int(np.clip(raw_y, min_y, max_y))

    gray_float = gray.astype(np.float32)
    vertical_gradient = np.abs(np.diff(gray_float, axis=0, prepend=gray_float[:1]))
    row_foreground = np.sum(foreground_mask[lo:hi + 1], axis=1).astype(np.float32)
    row_gradient = np.mean(vertical_gradient[lo:hi + 1], axis=1)
    offsets = np.abs(np.arange(lo, hi + 1) - raw_y).astype(np.float32)
    scores = row_foreground * 2.0 + row_gradient * 10.0 + offsets * 0.25
    return lo + int(np.argmin(scores))


def _find_overlap_between_pair(
    upper_image: np.ndarray,
    lower_image: np.ndarray,
    top_bar: int,
    bottom_bar: int,
    min_overlap_ratio: float = 0.08,
    max_overlap_ratio: float = 0.85,
    min_confidence: float = 0.62,
) -> dict[str, Any]:
    """Find the shared vertical region and synchronized crop lines."""
    upper_height, upper_width = upper_image.shape[:2]
    lower_height, lower_width = lower_image.shape[:2]
    width = min(upper_width, lower_width)
    upper_top = min(top_bar, upper_height - 1)
    lower_top = min(top_bar, lower_height - 1)
    upper_bottom = max(upper_top + 1, upper_height - bottom_bar)
    lower_bottom = max(lower_top + 1, lower_height - bottom_bar)
    upper_content_height = upper_bottom - upper_top
    lower_content_height = lower_bottom - lower_top

    no_match = {
        "matched": False,
        "confidence": 0.0,
        "raw_overlap_h": 0,
        "upper_cut_y": upper_bottom,
        "lower_cut_y": lower_top,
    }
    if min(width, upper_content_height, lower_content_height) < 48:
        return no_match

    ignore_left = max(16, int(width * 0.04))
    ignore_right = max(14, int(width * 0.03))
    content_left = ignore_left
    content_right = width - ignore_right
    if content_right - content_left < 16:
        return no_match

    upper_gray = cv2.cvtColor(
        upper_image[upper_top:upper_bottom, :width], cv2.COLOR_BGR2GRAY
    )
    lower_gray = cv2.cvtColor(
        lower_image[lower_top:lower_bottom, :width], cv2.COLOR_BGR2GRAY
    )
    upper_mask = _build_foreground_mask(upper_gray, ignore_left, ignore_right)
    lower_mask = _build_foreground_mask(lower_gray, ignore_left, ignore_right)

    min_overlap = max(24, int(min(upper_content_height, lower_content_height) * min_overlap_ratio))
    max_overlap = min(
        min(upper_content_height, lower_content_height),
        int(min(upper_content_height, lower_content_height) * max_overlap_ratio),
    )
    if max_overlap < min_overlap:
        return no_match

    best_score = -1.0
    best_overlap = 0
    sampled_columns = np.linspace(
        0,
        content_right - content_left - 1,
        num=min(384, content_right - content_left),
        dtype=int,
    )

    def score_overlap(
        overlap: int,
        *,
        row_step: int = 1,
        columns: np.ndarray = sampled_columns,
    ) -> float | None:
        upper_patch = upper_gray[-overlap:, content_left:content_right][::row_step][:, columns]
        lower_patch = lower_gray[:overlap, content_left:content_right][::row_step][:, columns]
        upper_foreground = (
            upper_mask[-overlap:, content_left:content_right][::row_step][:, columns] > 0
        )
        lower_foreground = (
            lower_mask[:overlap, content_left:content_right][::row_step][:, columns] > 0
        )
        union_foreground = upper_foreground | lower_foreground
        union_count = int(np.sum(union_foreground))
        if union_count < 40:
            return None

        intersection_count = int(np.sum(upper_foreground & lower_foreground))
        foreground_iou = intersection_count / float(union_count)
        mae = float(np.mean(np.abs(
            upper_patch[union_foreground].astype(np.float32)
            - lower_patch[union_foreground].astype(np.float32)
        ))) / 255.0
        pixel_similarity = max(0.0, 1.0 - mae * 2.5)

        upper_projection = np.mean(upper_foreground, axis=1)
        lower_projection = np.mean(lower_foreground, axis=1)
        if np.std(upper_projection) > 1e-4 and np.std(lower_projection) > 1e-4:
            projection_correlation = float(np.corrcoef(upper_projection, lower_projection)[0, 1])
            if not np.isfinite(projection_correlation):
                projection_correlation = foreground_iou
            projection_correlation = max(0.0, projection_correlation)
        else:
            projection_correlation = foreground_iou

        return (
            0.45 * foreground_iou
            + 0.35 * pixel_similarity
            + 0.20 * projection_correlation
        )

    coarse_step = max(4, min(8, min(upper_content_height, lower_content_height) // 200))
    coarse_candidates = list(range(min_overlap, max_overlap + 1, coarse_step))
    if not coarse_candidates or coarse_candidates[-1] != max_overlap:
        coarse_candidates.append(max_overlap)
    coarse_row_step = max(
        1, min(upper_content_height, lower_content_height) // 256
    )
    for overlap in coarse_candidates:
        score = score_overlap(overlap, row_step=coarse_row_step)
        if score is not None and score > best_score:
            best_score = score
            best_overlap = overlap

    if best_overlap:
        best_score = -1.0
        full_columns = np.arange(content_right - content_left, dtype=int)
        refine_start = max(min_overlap, best_overlap - coarse_step)
        refine_end = min(max_overlap, best_overlap + coarse_step)
        for overlap in range(refine_start, refine_end + 1):
            score = score_overlap(
                overlap,
                row_step=1,
                columns=full_columns,
            )
            if score is not None and score > best_score:
                best_score = score
                best_overlap = overlap

    if best_score < min_confidence or best_overlap < min_overlap:
        no_match["confidence"] = round(max(0.0, best_score), 4)
        return no_match

    sync_offset = best_overlap // 2
    raw_upper_cut = upper_bottom - best_overlap + sync_offset
    raw_lower_cut = lower_top + sync_offset
    lower_full_gray = cv2.cvtColor(lower_image[:, :width], cv2.COLOR_BGR2GRAY)
    lower_full_mask = _build_foreground_mask(
        lower_full_gray, ignore_left, ignore_right
    )
    refined_lower_cut = _refine_seam_to_whitespace(
        gray=lower_full_gray,
        foreground_mask=lower_full_mask,
        raw_y=raw_lower_cut,
        min_y=lower_top + 4,
        max_y=min(lower_bottom - 4, lower_top + best_overlap - 2),
        radius=20,
    )
    shift = refined_lower_cut - raw_lower_cut
    refined_upper_cut = int(np.clip(
        raw_upper_cut + shift, upper_top + 4, upper_bottom - 1
    ))

    return {
        "matched": True,
        "confidence": round(best_score, 4),
        "raw_overlap_h": best_overlap,
        "upper_cut_y": refined_upper_cut,
        "lower_cut_y": refined_lower_cut,
    }


def _save_pair_debug_image(
    upper_image: np.ndarray,
    lower_image: np.ndarray,
    pair_info: dict[str, Any],
    upper_name: str,
    lower_name: str,
    save_path: Path,
) -> None:
    """Save a side-by-side view of overlap and crop lines."""
    upper_height, upper_width = upper_image.shape[:2]
    lower_height, lower_width = lower_image.shape[:2]
    gap = 24
    header = 60
    canvas = np.full(
        (max(upper_height, lower_height) + header, upper_width + lower_width + gap, 3),
        240,
        dtype=np.uint8,
    )
    upper_view = upper_image.copy()
    lower_view = lower_image.copy()
    upper_cut = int(pair_info["upper_cut_y"])
    lower_cut = int(pair_info["lower_cut_y"])
    overlap = int(pair_info["raw_overlap_h"])

    cv2.line(upper_view, (0, upper_cut), (upper_width - 1, upper_cut), (0, 0, 255), 3)
    cv2.line(lower_view, (0, lower_cut), (lower_width - 1, lower_cut), (0, 0, 255), 3)
    if pair_info["matched"] and overlap > 0:
        for view, cut, width, height in (
            (upper_view, upper_cut, upper_width, upper_height),
            (lower_view, lower_cut, lower_width, lower_height),
        ):
            overlay = view.copy()
            cv2.rectangle(
                overlay,
                (0, max(0, cut - overlap // 2)),
                (width - 1, min(height - 1, cut + overlap // 2)),
                (0, 220, 0),
                -1,
            )
            view[:] = cv2.addWeighted(overlay, 0.18, view, 0.82, 0)
            cv2.line(view, (0, cut), (width - 1, cut), (0, 0, 255), 3)

    canvas[header:header + upper_height, :upper_width] = upper_view
    lower_x = upper_width + gap
    canvas[header:header + lower_height, lower_x:lower_x + lower_width] = lower_view
    status = (
        f"MATCHED confidence={pair_info['confidence']} overlap={overlap}px"
        if pair_info["matched"]
        else f"NO OVERLAP confidence={pair_info['confidence']}"
    )
    cv2.putText(
        canvas,
        f"{upper_name} cut={upper_cut}  ->  {lower_name} cut={lower_cut} | {status}",
        (12, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (20, 20, 20),
        2,
    )
    save_image_unicode(canvas, save_path)


def merge_long_images(
    image_dir: str | Path,
    direction: Literal["down", "up"] = "down",
    debug_flag: bool = False,
    output_dir: str | Path = "./output_merged",
) -> dict[str, Any]:
    """Merge timestamped screenshots into one long image and write crop mappings."""
    if not isinstance(direction, str) or direction.strip().lower() not in {"down", "up"}:
        raise ValueError("direction 必须为 'down' 或 'up'")
    direction_norm = direction.strip().lower()
    if not isinstance(debug_flag, bool):
        raise TypeError("debug_flag 必须为 bool")

    source_dir = Path(image_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(f"图片文件夹不存在：{source_dir}")
    target_dir = Path(output_dir).expanduser().resolve()
    merged_path = target_dir / "merged_long.jpg"
    paths = [
        path for path in source_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in _SUPPORTED_EXTS
        and path.resolve() != merged_path
    ]
    if not paths:
        raise ValueError(f"文件夹中没有支持的图片：{source_dir}")

    paths.sort(key=lambda path: (
        _video_time(path.name) is None,
        _video_time(path.name) if _video_time(path.name) is not None else 0.0,
        _natural_sort_key(path.name),
    ))
    ordered_paths = list(reversed(paths)) if direction_norm == "up" else paths
    images = [read_image_unicode(path) for path in ordered_paths]
    if any(image.shape[0] < 1 or image.shape[1] < 1 for image in images):
        raise ValueError("图片尺寸必须大于 0")

    top_bar, bottom_bar = _detect_fixed_bars(images)
    frame_count = len(images)
    keep_tops = [top_bar for _ in images]
    keep_bottoms = [
        max(top_bar + 1, image.shape[0] - bottom_bar) for image in images
    ]
    keep_tops[0] = 0
    keep_bottoms[-1] = images[-1].shape[0]

    pair_results: list[dict[str, Any]] = []
    for index in range(frame_count - 1):
        result = _find_overlap_between_pair(
            upper_image=images[index],
            lower_image=images[index + 1],
            top_bar=top_bar,
            bottom_bar=bottom_bar,
        )
        pair_results.append(result)
        if result["matched"]:
            keep_bottoms[index] = int(np.clip(
                result["upper_cut_y"], keep_tops[index] + 1,
                images[index].shape[0],
            ))
            keep_tops[index + 1] = int(np.clip(
                result["lower_cut_y"], 0, keep_bottoms[index + 1] - 1,
            ))

    canvas_width = max(image.shape[1] for image in images)
    kept_heights = [
        max(1, keep_bottoms[index] - keep_tops[index])
        for index in range(frame_count)
    ]
    total_height = sum(kept_heights)
    if max(canvas_width, total_height) > _MAX_JPEG_SIDE:
        raise ValueError(
            f"合并长图尺寸超过 JPEG 限制（{_MAX_JPEG_SIDE}px）："
            f"{canvas_width}x{total_height}"
        )
    if canvas_width * total_height > _MAX_CANVAS_PIXELS:
        raise ValueError(
            f"合并长图过大（{canvas_width * total_height} 像素）；请分目录合并较小批次"
        )

    canvas = np.full((total_height, canvas_width, 3), 255, dtype=np.uint8)
    segments: list[dict[str, Any]] = []
    y_cursor = 0
    for index, (path, image) in enumerate(zip(ordered_paths, images)):
        original_height, original_width = image.shape[:2]
        crop_top = keep_tops[index]
        crop_bottom = keep_bottoms[index]
        segment_height = crop_bottom - crop_top
        if segment_height < 1:
            raise ValueError(f"帧裁剪区域为空：{path.name}")

        crop = image[crop_top:crop_bottom, :original_width]
        canvas[y_cursor:y_cursor + segment_height, :original_width] = crop
        segments.append({
            "segment_index": index,
            "frame": path.name,
            "video_time": _video_time(path.name),
            "original_size": {"width": original_width, "height": original_height},
            "crop_box": {
                "x": 0,
                "y": int(crop_top),
                "width": int(original_width),
                "height": int(segment_height),
            },
            "canvas_box": {
                "x": 0,
                "y": int(y_cursor),
                "width": int(original_width),
                "height": int(segment_height),
            },
            "overlap_with_next": pair_results[index] if index < frame_count - 1 else None,
        })
        y_cursor += segment_height

    target_dir.mkdir(parents=True, exist_ok=True)
    save_image_unicode(canvas, merged_path)
    batches: list[dict[str, Any]] = []
    for start_index in range(0, frame_count, _BATCH_FRAME_COUNT):
        end_index = min(start_index + _BATCH_FRAME_COUNT, frame_count)
        first_box = segments[start_index]["canvas_box"]
        last_box = segments[end_index - 1]["canvas_box"]
        batch_top = first_box["y"]
        batch_bottom = last_box["y"] + last_box["height"]
        batch_id = len(batches) + 1
        batch_path = target_dir / f"batch_{batch_id:03d}.jpg"
        save_image_unicode(canvas[batch_top:batch_bottom], batch_path)
        batches.append({
            "batch_id": batch_id,
            "image_path": str(batch_path),
            "first_segment": start_index,
            "last_segment": end_index - 1,
            "frame_count": end_index - start_index,
            "height": batch_bottom - batch_top,
        })

    if debug_flag:
        debug_dir = target_dir / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        for index, pair_result in enumerate(pair_results):
            _save_pair_debug_image(
                upper_image=images[index],
                lower_image=images[index + 1],
                pair_info=pair_result,
                upper_name=ordered_paths[index].name,
                lower_name=ordered_paths[index + 1].name,
                save_path=debug_dir / (
                    f"pair_{index + 1:02d}_{ordered_paths[index].stem}"
                    f"_to_{ordered_paths[index + 1].stem}.jpg"
                ),
            )

        annotated = canvas.copy()
        for segment in segments:
            crop_box = segment["crop_box"]
            canvas_box = segment["canvas_box"]
            left = canvas_box["x"]
            top = canvas_box["y"]
            right = left + canvas_box["width"] - 1
            bottom = top + canvas_box["height"] - 1
            cv2.rectangle(annotated, (left, top), (right, bottom), (255, 140, 0), 2)
            label = (
                f"#{segment['segment_index']} {segment['frame']} "
                f"orig_y=[{crop_box['y']}..{crop_box['y'] + crop_box['height']}] "
                f"canvas_y={canvas_box['y']}"
            )
            cv2.putText(
                annotated,
                label,
                (12, min(total_height - 4, top + 26)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (20, 40, 220),
                2,
            )
        save_image_unicode(annotated, debug_dir / "merged_long_annotated.jpg")

    summary = {
        "direction": direction_norm,
        "fixed_bars": {"top_bar_px": top_bar, "bottom_bar_px": bottom_bar},
        "merged_image_path": str(merged_path),
        "merged_size": {"width": canvas_width, "height": total_height},
        "frame_count": frame_count,
        "batches": batches,
        "segments": segments,
    }
    summary_path = target_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _parse_debug_flag(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("debug_flag 必须是 true/false 或 1/0")


def main() -> int:
    parser = argparse.ArgumentParser(description="合并有重叠区域的聊天截图长图")
    parser.add_argument("image_dir", help="图片文件夹路径")
    parser.add_argument("direction", choices=("up", "down"), help="滚动方向")
    parser.add_argument("debug_flag", type=_parse_debug_flag, help="调试开关 true/false")
    parser.add_argument("output_dir", help="输出文件夹路径")
    args = parser.parse_args()
    result = merge_long_images(
        image_dir=args.image_dir,
        direction=args.direction,
        debug_flag=args.debug_flag,
        output_dir=args.output_dir,
    )
    print(
        f"合并完成：{result['merged_image_path']} "
        f"({result['merged_size']['width']}x{result['merged_size']['height']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
