from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from loguru import logger

from utils.chat_frame import read_image, save_image
from utils.frame_sort import frame_file_sort_key
from utils.paddleocr_main import FileExtractionError, run_ocr_raw

CROPPED_DIR_NAME = "frames_cropped"


def crop_chat_frames(
    input_dir: str | Path,
    debug_flag: bool = False,
    *,
    margin_ratios: tuple[float, float] | None = None,
) -> dict:
    """统一裁剪同一布局的截图，保留原图。

    正式流程传入分类帧的上下边距比例，避免重复检测造成像素漂移。
    单独调用时使用首张可定位边界的有效帧。
    输出至同级 frames_cropped。bounds 使用原图像素，正文为 [top_y, bottom_y)。
    整批尺寸必须一致。读写失败或边界不可用时抛出异常。
    """
    start = perf_counter()
    source = Path(input_dir).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{source}")
    target = source.with_name(CROPPED_DIR_NAME)
    if target == source or target.is_symlink():
        raise ValueError(f"裁剪输出目录无效：{target}")
    paths = sorted(
        (p for p in source.iterdir() if p.is_file()
         and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
         and not p.stem.lower().endswith("_debug")),
        key=frame_file_sort_key,
    )
    if not paths:
        raise ValueError(f"没有可裁剪的图片：{source}")
    target.mkdir(exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"裁剪输出目录必须为空：{target}")

    for reference in paths:
        image = read_image(reference)
        height, width = image.shape[:2]
        if margin_ratios is not None:
            top, bottom = content_bounds(height, *margin_ratios)
            bounds = {
                "height": height, "width": width, "top_y": top, "bottom_y": bottom,
                "content_height": bottom - top, "top_ratio": margin_ratios[0],
                "bottom_ratio": margin_ratios[1],
            }
            break
        try:
            bounds = calculate_chat_ui_bounds(image)
        except ValueError as exc:
            logger.warning("无法定位正文边界，尝试下一帧：{} ({})", reference.name, exc)
            continue
        break
    else:
        raise ValueError(f"所有帧均无法定位正文边界：{source}")

    top, bottom = bounds["top_y"], bounds["bottom_y"]
    if not 0 <= top < bottom <= height:
        raise ValueError(f"无效正文范围：[{top}, {bottom})，原图高度 {height}")
    with TemporaryDirectory(dir=target) as staging:
        stage = Path(staging)
        for path in paths:
            frame = image if path == reference else read_image(path)
            if frame.shape[:2] != (height, width):
                raise ValueError(f"图片尺寸不一致：{path.name}，期望 {width}x{height}")
            save_image(frame[top:bottom, :], stage / path.name)
        if debug_flag:
            preview = image.copy()
            cv2.line(preview, (0, top), (width - 1, top), (0, 0, 255), 2)
            cv2.line(preview, (0, bottom), (width - 1, bottom), (255, 0, 0), 2)
            save_image(preview, stage / "debug" / "bounds.png")
            logger.debug("正文裁剪 reference={} y=[{}, {}) count={} elapsed={:.3f}s",
                         reference.name, top, bottom, len(paths), perf_counter() - start)
        for item in list(stage.iterdir()):
            item.rename(target / item.name)
    return {
        "input_dir": str(source), "output_dir": str(target),
        "total_count": len(paths), "cropped_count": len(paths), "failed_count": 0,
        "reference_frame": reference.name, "bounds": bounds,
        "bounds_source": "classification" if margin_ratios is not None else "frame",
    }


def content_bounds(height: int, top_margin_ratio: float, bottom_margin_ratio: float) -> tuple[int, int]:
    """Convert excluded top/bottom proportions to the half-open content interval."""
    for ratio in (top_margin_ratio, bottom_margin_ratio):
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 <= ratio < 1:
            raise ValueError("上下边距必须是 [0, 1) 范围内的比例")
    if top_margin_ratio + bottom_margin_ratio >= 1:
        raise ValueError("上下边距之和必须小于 1")
    top_y = round(height * top_margin_ratio)
    bottom_y = height - round(height * bottom_margin_ratio)
    if bottom_y <= top_y:
        raise ValueError("裁剪后聊天正文区域为空")
    return top_y, bottom_y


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


def recognize_recipient(image, top_y, ocr_engine=None, debug=False,
                        debug_path="topdebug.png"):
    """从顶部区域 OCR 结果中，选择最靠近底部边界中点的文字框。

    ocr_engine 为空时复用 paddleocr_main 的进程级单例，与 ocr_Chat 使用同一个
    PaddleOCR 实例和全局锁。debug=True 时输出日志，并把带 OCR 文字框和目标点
    的顶部截图保存到 debug_path（默认 topdebug.png）。
    """
    original, _ = _load_image(image)
    h, w = original.shape[:2]

    # debug 同时控制日志与 topdebug.png；False 时不产生任何输出。
    log = logger.debug if debug else (lambda *args, **kwargs: None)

    # 保留顶部区域完整宽度，避免长接收者名称被裁断。
    region = original[:top_y, :]

    log(
        "[recipient] crop top_y={} region={}x{} source={}x{} engine={}",
        top_y, region.shape[1], region.shape[0], w, h,
        "shared" if ocr_engine is None else "injected",
    )

    result = run_ocr_raw(region, cls=True, engine=ocr_engine)
    lines = (result or [[]])[0] or []
    log("[recipient] pages={} lines={}", len(result or []), len(lines))

    # 目标点：顶部区域底边的水平中点。
    target_x = w / 2
    target_y = top_y

    annotated = region.copy() if debug else None
    if annotated is not None:
        marker_x = int(round(target_x))
        marker_y = min(int(round(target_y)), max(0, top_y - 1))
        cv2.drawMarker(annotated, (marker_x, marker_y), (255, 0, 255),
                       cv2.MARKER_CROSS, 14, 2)

    best_text = ""
    best_key = None
    best_index = None
    best_points = None
    drawn = []

    for index, line in enumerate(lines):
        if not line or len(line) < 2 or not line[0] or not line[1]:
            continue

        box = line[0]
        text = str(line[1][0]).strip()
        confidence = float(line[1][1])

        if not text:
            continue

        points = np.asarray(box).reshape(-1, 2).astype(int)
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]

        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)

        # 计算目标点到文字框矩形的距离。
        # 如果接收者名称较长并横跨中心点，水平距离为 0，不会因文字长度被惩罚。
        dx = max(left - target_x, 0, target_x - right)
        dy = max(top - target_y, 0, target_y - bottom)
        distance = (dx ** 2 + dy ** 2) ** 0.5

        log(
            "[recipient] line={} text={!r} score={} box={} distance={:.1f}",
            index, text, confidence, box, distance,
        )

        # 优先选择几何距离最近的文字框；距离相同时选择置信度更高的结果。
        key = (distance, -confidence)
        if best_key is None or key < best_key:
            best_key = key
            best_text = text
            best_index = index
            best_points = points

        if annotated is not None:
            cv2.polylines(annotated, [points], True, (0, 180, 0), 2)
            label = f"#{index} {confidence:.2f}"
            cv2.putText(annotated, label, (int(points[:, 0].min()), max(12, int(points[:, 1].min()) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1,
                        cv2.LINE_AA)
            drawn.append((points, label))

    log(
        "[recipient] chosen index={} text={!r} key=(distance, -score)={}",
        best_index, best_text, best_key,
    )

    if annotated is not None:
        if best_points is not None:
            cv2.polylines(annotated, [best_points], True, (0, 0, 255), 3)
        save_image(annotated, debug_path)
        log("[recipient] saved={}", debug_path)

    return best_text

def calculate_chat_ui_bounds(image, debug=False, ocr_engine=None, with_recipient=False):
    """
    输入：
        图片路径 或 OpenCV BGR ndarray
        with_recipient=True 时才会识别顶部接收者（会触发一次 OCR）

    输出：
        {
            width, height,
            top_y,
            bottom_y,
            top_ratio,
            bottom_ratio,
            content_height,
            recipient (开启标题识别时返回)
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
        "width": w,
        "height": h,
        "top_y": top_y,
        "bottom_y": bottom_y,
        "content_height": bottom_y - top_y,
        "top_ratio": round(top_y / h, 5),
        "bottom_ratio": round(
            (h - bottom_y) / h, 5
        )
    }

    if with_recipient or ocr_engine is not None:
        try:
            result["recipient"] = recognize_recipient(
                original, top_y, ocr_engine, debug=debug
            ) or None
        except FileExtractionError as exc:
            # 标题识别失败不影响已检测的正文边界，正文 OCR 错误仍由调用方处理。
            logger.warning("未能识别聊天标题，保留正文边界，错误类型为 {}", exc.code)
            result["recipient"] = None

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

    image_path =r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261212_213435_615866_de185b05\keyframes_reverse\frame_61_6.100s.png"

    result = calculate_chat_ui_bounds(
        image_path,
        debug=False,
        with_recipient=True
    )
    print(result)
