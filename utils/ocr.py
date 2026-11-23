"""PaddleOCR adapter. The OCR engine is initialized only after CHAT routing."""

from __future__ import annotations

from typing import Any

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        from paddleocr import PaddleOCR

        _engine = PaddleOCR(use_angle_cls=True, lang="ch")
    return _engine


def run_ocr(frame: Any, frame_index: int, timestamp: float) -> dict[str, Any]:
    result = _get_engine().ocr(frame, cls=True)
    texts = []
    for page in result or []:
        for item in page or []:
            if not item or len(item) < 2:
                continue
            points, recognition = item
            if not points or not recognition:
                continue
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            text, confidence = recognition[0], float(recognition[1])
            texts.append({"text": str(text), "confidence": confidence,
                          "bbox": [min(xs), min(ys), max(xs), max(ys)]})
    return {"frame_index": frame_index, "timestamp": timestamp, "texts": texts}
