"""通过 OCR HTTP 服务识别 artifacts/middle.jpg。"""

from __future__ import annotations

import os
from pathlib import Path
from pprint import pprint
from typing import Any

import cv2
import numpy as np
import requests

from business.paddleocr_bussiness_main import DEFAULT_API_KEY


IMAGE_PATH = Path(__file__).resolve().parent / "artifacts" / "middle.jpg"
OCR_URL = os.environ.get(
    "OCR_INTERFACE_URL",
    "http://127.0.0.1:8010/api/ocr/recognize",
)


def test_paddleocr_middle_image() -> list[list[Any]]:
    """编码测试图片为 PNG，通过 HTTP POST 上传并返回 OCR 结果。"""
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"测试图片不存在: {IMAGE_PATH}")

    image_bytes = np.fromfile(str(IMAGE_PATH), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"测试图片无法解码: {IMAGE_PATH}")

    encoded_ok, encoded_image = cv2.imencode(".png", image)
    if not encoded_ok:
        raise ValueError("测试图片编码为 PNG 失败")

    api_key = os.environ.get("PADDLE_OCR_API_KEY", DEFAULT_API_KEY)
    response = requests.post(
        OCR_URL,
        headers={"Authorization": f"Bearer {api_key}", "key": api_key},
        files={"file": ("image.png", encoded_image.tobytes(), "image/png")},
        timeout=30,
        allow_redirects=False,
    )
    if not 200 <= response.status_code < 300:
        raise RuntimeError(
            f"OCR 服务请求失败: HTTP {response.status_code}; {response.text[:1000]}"
        )

    payload = response.json()
    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("OCR 服务响应缺少 items 列表")
    return items


if __name__ == "__main__":
    test_paddleocr_middle_image()




