from __future__ import annotations

import mimetypes
from datetime import datetime
from functools import lru_cache
import threading
from typing import Any

import cv2
import numpy as np

MAX_OCR_IMAGE_EDGE = 2400
PIPELINE_VERSION = 3
_OCR_LOCK = threading.RLock()
_OCR_ENGINE: Any = None


class FileExtractionError(RuntimeError):
    """Raised when OCR image handling or inference fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _box_sort_key(box: Any) -> tuple[float, float]:
    """Sort OCR boxes top-to-bottom, then left-to-right."""
    points = np.asarray(box, dtype=float).reshape(-1, 2)
    return float(points[:, 1].min()), float(points[:, 0].min())


@lru_cache(maxsize=1)
def get_paddle_ocr():
    """Return the process-wide PaddleOCR instance, creating it only once."""
    global _OCR_ENGINE
    with _OCR_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except Exception as exc:
            raise FileExtractionError("ocr_failed", "PaddleOCR engine is not available") from exc
        try:
            _OCR_ENGINE = PaddleOCR(
                use_angle_cls=True,
                lang="ch",
                show_log=False,
                # Preserve the short edge of tall chat screenshots for detection.
                det_limit_type="min",
                det_limit_side_len=640,
            )
        except Exception as exc:
            raise FileExtractionError("ocr_failed", "PaddleOCR engine could not be initialized") from exc
        return _OCR_ENGINE

def _now_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _guess_mime_type(file_path: str) -> str | None:
    return mimetypes.guess_type(file_path)[0]


def _load_image(file_path: str) -> np.ndarray:
    # OpenCV's Windows imread cannot reliably open Unicode filenames.
    try:
        encoded = np.fromfile(file_path, dtype=np.uint8)
    except OSError as exc:
        raise FileExtractionError("invalid_image", "image cannot be opened") from exc
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None:
        raise FileExtractionError("invalid_image", "image cannot be opened")

    height, width = image.shape[:2]
    max_edge = max(height, width)
    if max_edge > MAX_OCR_IMAGE_EDGE:
        scale = MAX_OCR_IMAGE_EDGE / max_edge
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image

def _normalize_ocr_result(raw_result: Any) -> list[tuple[Any, str, float | None]]:
    """Normalize PaddleOCR results across different PaddleOCR return shapes."""
    items: list[tuple[Any, str, float | None]] = []

    def add_item(item: Any) -> None:
        if not item or len(item) < 2:
            return
        box = item[0]
        payload = item[1]
        text = payload[0] if isinstance(payload, (list, tuple)) and payload else ""
        confidence = payload[1] if isinstance(payload, (list, tuple)) and len(payload) > 1 else None
        if str(text).strip():
            items.append((box, str(text).strip(), _safe_float(confidence)))

    for page_or_item in raw_result or []:
        if (
            isinstance(page_or_item, (list, tuple))
            and len(page_or_item) >= 2
            and isinstance(page_or_item[1], (list, tuple))
            and page_or_item[1]
            and isinstance(page_or_item[1][0], str)
        ):
            add_item(page_or_item)
            continue
        for item in page_or_item or []:
            add_item(item)
    return items

def _run_ocr(
    image_or_path: str | np.ndarray, *, engine: Any = None,
) -> list[tuple[Any, str, float | None]]:
    """Run PaddleOCR on one image and return normalized line observations.

    Args:
        image_or_path: BGR ``np.ndarray`` (preferred; avoids the Windows Unicode
            path problem) or a file path that PaddleOCR 2.x can read directly.
        engine: Optional pre-built PaddleOCR instance, i.e. any object exposing
            ``ocr(img, cls=True)``. Pass one in to reuse a loaded model instead
            of constructing a new engine for every call.

    Returns:
        One ``(box, text, confidence)`` tuple per detected text line, in the
        engine's native order. ``box`` is the 4-point polygon
        ``[[x, y], [x, y], [x, y], [x, y]]`` in input-image pixel coordinates
        (no rescaling is applied here), ``text`` is stripped and non-empty, and
        ``confidence`` is ``float | None`` when the backend omits it.

    Raises:
        FileExtractionError: ``ocr_failed`` if the engine cannot be created or
            inference raises.
    """
    return _normalize_ocr_result(run_ocr_raw(image_or_path, cls=True, engine=engine))


def run_ocr_raw(
    image_or_path: str | np.ndarray,
    *,
    cls: bool = True,
    engine: Any = None,
) -> Any:
    """Run PaddleOCR under the process-wide lock and return its native result."""
    try:
        with _OCR_LOCK:
            ocr = get_paddle_ocr() if engine is None else engine
            return ocr.ocr(image_or_path, cls=cls)
    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError("ocr_failed", f"OCR failed: {exc}") from exc


def extract_text_from_roi_image(roi: np.ndarray) -> str:
    """Generic OCR helper for an externally supplied ROI image."""
    if roi.size == 0:
        raise FileExtractionError("invalid_image", "empty OCR image region")
    items = _run_ocr(roi)
    return "\n".join(text for _, text, _ in sorted(items, key=lambda item: _box_sort_key(item[0]))).strip()
