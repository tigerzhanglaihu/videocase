"""Conservatively remove near-duplicate images using perceptual hashes."""

from __future__ import annotations

import shutil
from pathlib import Path

import imagehash
from PIL import Image
from loguru import logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def filter_similar_images(
    image_dir: str | Path,
    output_dir: str | Path | None = None,
    threshold: int = 4,
) -> list[Path]:
    """Keep the first image in each pHash-near-duplicate group.

    Images are sorted by filename and compared only with previously retained
    hashes. Unreadable images are retained conservatively and have no hash.
    Returned paths always point to the original input images.
    """
    source = Path(image_dir).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{source}")
    if not isinstance(threshold, int) or threshold < 0:
        raise ValueError("threshold 必须是非负整数")

    target = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    if target is not None and (target == source or source in target.parents):
        raise ValueError("输出目录不能与输入目录相同，也不能位于输入目录中")

    image_paths = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    kept: list[Path] = []
    kept_hashes: list[imagehash.ImageHash] = []
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)
    logger.info("Dedup start: source={} images={} threshold={} output={}",
                source, len(image_paths), threshold, target)
    skipped = 0

    for path in image_paths:
        try:
            with Image.open(path) as image:
                current_hash = imagehash.phash(image.convert("RGB"))
        except Exception:
            # A decode failure must not silently remove a potentially useful frame.
            logger.warning("Unreadable image kept: {}", path.name)
            kept.append(path)
            if target is not None:
                shutil.copy2(path, target / path.name)
            continue

        nearest = min(
            (current_hash - previous_hash for previous_hash in kept_hashes), default=None
        )
        if nearest is not None and nearest <= threshold:
            skipped += 1
            logger.debug("Skip {}: pHash distance {} <= {}", path.name, nearest, threshold)
            continue

        kept.append(path)
        kept_hashes.append(current_hash)
        logger.debug("Keep {}: pHash distance {}", path.name, nearest)
        if target is not None:
            shutil.copy2(path, target / path.name)

    logger.info("Dedup done: kept={} skipped={} output={}", len(kept), skipped, target)
    return kept


if __name__ == "__main__":
    filter_similar_images(r'F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261122_194421_798327_d5e0853d\frames',r'F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261122_194421_798327_d5e0853d\ttframes')