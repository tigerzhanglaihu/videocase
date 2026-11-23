"""Merge selected video keyframes into traceable vertical OCR inputs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from utils.chat_frame import read_image, save_image
from utils.config import CHAT_IMAGE_MERGE_CONFIG

_VIDEO_TIME_PATTERN = re.compile(r"_(\d+(?:\.\d+)?)s(?:\.[^.]+)?$", re.IGNORECASE)


def merge_keyframes_to_long_images(
    image_paths: list[str | Path],
    output_dir: str | Path,
    batch_size: int | None = None,
) -> list[dict[str, Any]]:
    """Stack keyframes vertically in batches and save source-coordinate metadata."""
    if not CHAT_IMAGE_MERGE_CONFIG.get("enabled", True):
        return []
    size = batch_size if batch_size is not None else int(CHAT_IMAGE_MERGE_CONFIG.get("batch_size", 10))
    if size < 1:
        raise ValueError("batch_size 必须为正数")

    sources = [Path(path).expanduser().resolve() for path in image_paths]
    if not sources:
        raise ValueError("至少需要一张关键帧图片")
    if any(not path.is_file() for path in sources):
        raise FileNotFoundError("关键帧列表中包含不存在的图片")
    sources.sort(key=lambda path: (
        _video_time(path.name) is None,
        _video_time(path.name) if _video_time(path.name) is not None else 0.0,
        _natural_sort_key(path.name),
    ))

    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"输出目录必须为空：{target}")

    batches: list[dict[str, Any]] = []
    for offset in range(0, len(sources), size):
        batch_id = offset // size + 1
        paths = sources[offset:offset + size]
        images = [read_image(path) for path in paths]
        width = max(image.shape[1] for image in images)
        total_height = sum(image.shape[0] for image in images)
        canvas = np.full((total_height, width, 3), 255, dtype=np.uint8)
        y_offset = 0
        frame_metadata: list[dict[str, Any]] = []
        for path, image in zip(paths, images):
            height, frame_width = image.shape[:2]
            canvas[y_offset:y_offset + height, :frame_width] = image
            frame_metadata.append({
                "frame": path.name,
                "video_time": _video_time(path.name),
                "y_offset": y_offset,
                "height": height,
            })
            y_offset += height
        output_path = target / f"batch_{batch_id:03d}.jpg"
        save_image(canvas, output_path)
        batches.append({
            "batch_id": batch_id,
            "image_path": str(output_path),
            "frames": frame_metadata,
            "frame_count": len(paths),
        })

    (target / "summary.json").write_text(
        json.dumps(batches, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return batches


def merge_keyframe_directory_to_long_images(
    keyframe_dir: str | Path,
    summary_dir: str | Path,
    batch_size: int | None = None,
) -> list[dict[str, Any]]:
    """Merge all supported images in a keyframe folder into a summary folder."""
    source = Path(keyframe_dir).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"关键帧目录不存在：{source}")
    paths = [
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    if not paths:
        raise ValueError(f"目录中没有图片：{source}")
    return merge_keyframes_to_long_images(paths, summary_dir, batch_size)


def _video_time(filename: str) -> float | None:
    match = _VIDEO_TIME_PATTERN.search(filename)
    return float(match.group(1)) if match else None


def _natural_sort_key(value: str) -> tuple[tuple[int, object], ...]:
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", value)
    )
