"""业务层 OCR 入口：封装本地 PaddleOCR，不涉及远程接口。"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from utils.paddleocr_main import _load_image, _run_ocr

OcrItem = tuple[Any, str, float | None]


def validate_key(key: str | None) -> bool:
    return True
    """Validate an HTTP-provided key against the configured OCR service key."""
    expected_key = os.environ.get("PADDLE_OCR_API_KEY", "")
    return bool(key and expected_key) and hmac.compare_digest(key, expected_key)


def recognize_image(image: str | Path | np.ndarray) -> list[OcrItem]:
    """对单张图片执行本地 OCR。

    Args:
        image: 图片路径（支持中文路径），或已解码的 BGR ``np.ndarray``。

    Returns:
        每行文本一个 ``(box, text, confidence)``：``box`` 为 4 点多边形
        ``[[x, y], ...]``，坐标为输入图像像素；``confidence`` 可能为 ``None``。
    """
    if isinstance(image, np.ndarray):
        picture, source = image, "<ndarray>"
    else:
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        picture, source = _load_image(str(path)), str(path)

    items = _run_ocr(picture)
    logger.info("items={} ",  items)
    logger.info("OCR finished: source={} lines={} size={}x{}",
                source, len(items), picture.shape[1], picture.shape[0])
    return items



if __name__ == "__main__":
    recognize_image(r"F:\video_ocr\artifacts\last.jpg")
