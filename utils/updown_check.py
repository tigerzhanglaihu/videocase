import cv2
import numpy as np
from pathlib import Path


def _load_image(image):
    """加载图片，统一转换为灰度图。"""
    if isinstance(image, (str, Path)):
        image = cv2.imread(str(image))

    if image is None:
        raise ValueError("无法读取图片")

    if len(image.shape) == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return image, gray

def _detect_top_boundary(gray):
    """
    顶部检测：
    寻找标题栏底部的弱水平分割线。

    不搜索整个顶部区域，避免标题文字和头像干扰。
    """
    h, w = gray.shape

    # 搜索范围：图片高度的 9% ~ 10.5%
    start = int(h * 0.09)
    end = int(h * 0.105)

    # 相邻行像素差异
    diff = np.abs(
        gray[1:].astype(np.int16)
        - gray[:-1].astype(np.int16)
    )

    # 计算每一行的平均变化量
    row_score = diff.mean(axis=1)

    # 只搜索指定范围
    scores = row_score[start - 1:end - 1]

    if len(scores) == 0:
        raise ValueError("顶部搜索范围无效")

    boundary = start + int(np.argmax(scores))

    return boundary


def _detect_bottom_boundary(gray):
    """
    底部检测：
    寻找聊天内容区与输入工具栏之间的横向边界。

    使用横向连续性，排除聊天文字和气泡边缘。
    """
    h, w = gray.shape

    # 搜索范围：图片高度的 86% ~ 94%
    start = int(h * 0.86)
    end = int(h * 0.94)

    diff = np.abs(
        gray[1:].astype(np.int16)
        - gray[:-1].astype(np.int16)
    )

    # 每行统计明显变化的像素比例
    row_score = (
        diff[start - 1:end - 1] > 3
    ).mean(axis=1)

    if len(row_score) == 0:
        raise ValueError("底部搜索范围无效")

    boundary = start + int(np.argmax(row_score))

    return boundary


def calculate_chat_ui_bounds(image, debug=False):
    """
    输入：
        图片路径 或 OpenCV BGR ndarray

    输出：
        {
            top_y,
            bottom_y,
            top_ratio,
            bottom_ratio,
            content_height
        }
    """

    original, gray = _load_image(image)

    h, w = gray.shape

    # 分别检测顶部和底部
    top_y = _detect_top_boundary(gray)
    bottom_y = _detect_bottom_boundary(gray)

    if bottom_y <= top_y:
        raise ValueError("检测结果异常")

    result = {
        "top_ratio": round(top_y / h, 5),
        "bottom_ratio": round(
            (h - bottom_y) / h, 5
        )
    }

    if debug:
        output = original.copy()
        # 红色：顶部边界
        cv2.line(
            output,
            (0, top_y),
            (w, top_y),
            (0, 0, 255),
            2
        )
        # 蓝色：底部边界
        cv2.line(
            output,
            (0, bottom_y),
            (w, bottom_y),
            (255, 0, 0),
            2
        )

        cv2.imwrite("debug_bounds.jpg", output)

    return result


if __name__ == "__main__":

    image_path =r"F:\video_ocr\artifacts\middle.jpg"

    result = calculate_chat_ui_bounds(
        image_path,
        debug=True
    )

    print(result)
