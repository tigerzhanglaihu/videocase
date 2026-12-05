"""PaddleOCR adapter. The OCR engine is initialized only after CHAT routing."""

from __future__ import annotations

from typing import Any

from utils.paddleocr_main import _run_ocr


def run_ocr(frame: Any, frame_index: int, timestamp: float) -> dict[str, Any]:
    texts = []
    for points, text, confidence in _run_ocr(frame):
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        texts.append({
            "text": text,
            "confidence": float(confidence) if confidence is not None else 0.0,
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
        })
    return {"frame_index": frame_index, "timestamp": timestamp, "texts": texts}
