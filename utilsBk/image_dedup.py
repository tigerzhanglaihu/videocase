"""Filter adjacent near-duplicate images using perceptual hashes."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

import imagehash
from PIL import Image
from loguru import logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def filter_similar_images(
    input_dir: str | Path,
    output_dir: str | Path,
    similarity_threshold: float = 0.95,
    debug: bool = False,
) -> dict[str, int | list[str]]:
    """Copy non-duplicate images, comparing each image with the last kept one.

    Images are processed in natural filename order. The first readable image is
    retained as the initial baseline. A later image is filtered only when its
    pHash similarity to the baseline is strictly greater than the threshold.
    An unreadable image is retained conservatively and does not replace the
    pHash baseline.
    """
    source = Path(input_dir).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{source}")
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not math.isfinite(similarity_threshold)
        or not 0.0 <= similarity_threshold <= 1.0
    ):
        raise ValueError("similarity_threshold 必须在 [0, 1] 范围内")
    if target == source or source in target.parents:
        raise ValueError("输出目录不能与输入目录相同，也不能位于输入目录中")
    if target.exists():
        if not target.is_dir():
            raise NotADirectoryError(f"输出路径不是目录：{target}")
        if any(target.iterdir()):
            raise FileExistsError(f"输出目录必须为空：{target}")
    else:
        target.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        (
            path for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: _natural_sort_key(path.name),
    )
    kept_files: list[str] = []
    removed_files: list[str] = []
    baseline_hash: imagehash.ImageHash | None = None
    baseline_name: str | None = None

    for path in image_paths:
        try:
            with Image.open(path) as image:
                current_hash = imagehash.phash(image.convert("RGB"))
        except Exception as exc:
            shutil.copy2(path, target / path.name)
            kept_files.append(path.name)
            if debug:
                logger.debug(
                    "[image_dedup] file={} decision=keep_unreadable error_type={}",
                    path.name, type(exc).__name__,
                )
            continue

        if baseline_hash is None:
            shutil.copy2(path, target / path.name)
            kept_files.append(path.name)
            baseline_hash, baseline_name = current_hash, path.name
            if debug:
                logger.debug(
                    "[image_dedup] file={} decision=keep_initial_baseline", path.name
                )
            continue

        hamming_distance = int(current_hash - baseline_hash)
        hash_bits = int(current_hash.hash.size)
        similarity = 1.0 - hamming_distance / hash_bits
        is_similar = similarity > similarity_threshold
        if debug:
            logger.debug(
                "[image_dedup] baseline={} current={} hamming_distance={} hash_bits={} similarity={:.6f} threshold={:.6f} decision={}",
                baseline_name, path.name, hamming_distance, hash_bits,
                similarity, similarity_threshold,
                "remove" if is_similar else "keep_and_update_baseline",
            )

        if is_similar:
            removed_files.append(path.name)
            continue

        shutil.copy2(path, target / path.name)
        kept_files.append(path.name)
        baseline_hash, baseline_name = current_hash, path.name

    return {
        "total": len(image_paths),
        "kept": len(kept_files),
        "removed": len(removed_files),
        "removed_files": removed_files,
    }


def _natural_sort_key(value: str) -> tuple[tuple[int, object], ...]:
    """Sort digit runs numerically while preserving case-insensitive text order."""
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", value)
    )


if __name__ == "__main__":
    filter_similar_images(
        r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261123_210223_395528_7f298a86\frames",
        r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261123_210223_395528_7f298a86\keyframes",
        debug=True,
    )
