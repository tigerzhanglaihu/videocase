"""Image helpers for locating a chat-content anchor across screenshots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class AnchorMatch:
    """Best template-match result in coordinates of the full target image."""

    found: bool
    score: float | None
    position: tuple[int, int] | None
    at_top: bool


def read_image(image_path: str | Path) -> np.ndarray:
    """Read an image through NumPy so paths containing Chinese characters work."""
    path = Path(image_path)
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


def save_image(image: np.ndarray, output_path: str | Path) -> None:
    """Save an image through OpenCV encoding and NumPy file output."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".jpg"
    if suffix == ".jpeg":
        suffix = ".jpg"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        raise RuntimeError(f"图片保存失败：{path}")
    try:
        encoded.tofile(str(path))
    except OSError as exc:
        raise RuntimeError(f"图片保存失败：{path}") from exc


def crop_bottom_anchor(
    image: np.ndarray,
    *,
    top_ratio: float = 0.68,
    bottom_ratio: float = 0.88,
    left_ratio: float = 0.05,
    right_ratio: float = 0.95,
) -> np.ndarray:
    """Crop an anchor from the lower chat-message area, above the input bar."""
    _validate_crop_ratios(top_ratio, bottom_ratio, left_ratio, right_ratio)
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("无法从空图片裁剪锚点")
    height, width = image.shape[:2]
    x1, x2 = int(width * left_ratio), int(width * right_ratio)
    y1, y2 = int(height * top_ratio), int(height * bottom_ratio)
    anchor = image[y1:y2, x1:x2]
    if anchor.size == 0:
        raise ValueError("锚点裁剪区域为空，请检查裁剪比例或图片尺寸")
    return anchor.copy()


def get_bottom_anchor(
    image_path: str | Path,
    output_path: str | Path | None = None,
    top_ratio: float = 0.68,
    bottom_ratio: float = 0.88,
    left_ratio: float = 0.05,
    right_ratio: float = 0.95,
) -> np.ndarray:
    """Read and crop the chat-content anchor; optionally save it for inspection."""
    anchor = crop_bottom_anchor(
        read_image(image_path),
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
        left_ratio=left_ratio,
        right_ratio=right_ratio,
    )
    if output_path is not None:
        save_image(anchor, output_path)
    return anchor


def locate_anchor(
    anchor_image: str | Path | np.ndarray,
    next_image: str | Path | np.ndarray,
    match_threshold: float = 0.80,
    top_threshold: float = 0.25,
    search_top_ratio: float = 0.05,
    search_bottom_ratio: float = 0.92,
) -> AnchorMatch:
    """Locate an anchor and report match quality and full-image coordinates."""
    _validate_match_parameters(match_threshold, top_threshold,
                               search_top_ratio, search_bottom_ratio)
    anchor = read_image(anchor_image) if isinstance(anchor_image, (str, Path)) else anchor_image
    image = read_image(next_image) if isinstance(next_image, (str, Path)) else next_image
    anchor_gray = _to_gray(anchor)
    image_gray = _to_gray(image)

    height, width = image_gray.shape
    anchor_height, anchor_width = anchor_gray.shape
    search_y1 = int(height * search_top_ratio)
    search_y2 = int(height * search_bottom_ratio)
    search_area = image_gray[search_y1:search_y2, :]
    if (search_area.size == 0 or anchor_height > search_area.shape[0]
            or anchor_width > search_area.shape[1]):
        return AnchorMatch(False, None, None, False)

    # A constant template makes TM_CCOEFF_NORMED uninformative and can produce
    # a perfect score at every position, so treat it as not locatable.
    if float(np.std(anchor_gray)) < 1e-6:
        return AnchorMatch(False, None, None, False)

    result = cv2.matchTemplate(search_area, anchor_gray, cv2.TM_CCOEFF_NORMED)
    _, maximum, _, location = cv2.minMaxLoc(result)
    score = float(maximum)
    if not np.isfinite(score):
        return AnchorMatch(False, None, None, False)
    x, y = int(location[0]), search_y1 + int(location[1])
    found = score >= match_threshold
    return AnchorMatch(found, score, (x, y), found and y <= int(height * top_threshold))


def find_anchor_at_top(
    anchor_image: str | Path | np.ndarray,
    next_image: str | Path | np.ndarray,
    match_threshold: float = 0.80,
    top_threshold: float = 0.25,
    search_top_ratio: float = 0.05,
    search_bottom_ratio: float = 0.92,
) -> bool:
    """Compatibility helper: return true only for a confident top-region match."""
    match = locate_anchor(
        anchor_image,
        next_image,
        match_threshold=match_threshold,
        top_threshold=top_threshold,
        search_top_ratio=search_top_ratio,
        search_bottom_ratio=search_bottom_ratio,
    )
    return match.found and match.at_top


def _to_gray(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("锚点和目标图片必须是非空图像")
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("图片必须是灰度、BGR 或 BGRA 格式")


def _validate_crop_ratios(top: float, bottom: float, left: float, right: float) -> None:
    if not (0.0 <= top < bottom <= 1.0):
        raise ValueError("垂直裁剪比例必须满足 0 <= top < bottom <= 1")
    if not (0.0 <= left < right <= 1.0):
        raise ValueError("水平裁剪比例必须满足 0 <= left < right <= 1")


def _validate_match_parameters(
    match_threshold: float,
    top_threshold: float,
    search_top_ratio: float,
    search_bottom_ratio: float,
) -> None:
    if not 0.0 < match_threshold <= 1.0:
        raise ValueError("match_threshold 必须在 (0, 1] 范围内")
    if not 0.0 <= top_threshold <= 1.0:
        raise ValueError("top_threshold 必须在 [0, 1] 范围内")
    if not 0.0 <= search_top_ratio < search_bottom_ratio <= 1.0:
        raise ValueError("搜索区域比例必须满足 0 <= top < bottom <= 1")
