"""Sample 40%/50%/60% frames and classify the video."""

from __future__ import annotations

import cv2
import os
from typing import Callable
from loguru import logger

from utils.classifier import Classification
from utils.chat_screenshot_detector import detect_chat_app
from utils.updown_check import calculate_chat_ui_bounds


RATIOS = (0.4, 0.5, 0.6)


def detect_chat_video(
    video_path: str,
    debug: bool = False,
    *,
    on_chat_match: Callable[[object], None] | None = None,
) -> str:
    """
    检测录屏视频是否为微信或 QQ 聊天界面（单次打开视频 + 抽取最多 3 帧 + 命中即停）。

    流程：
    1. 读取视频基础信息（总帧数、FPS、分辨率、时长）。
    2. 根据视频总帧数计算 3 个均匀分布的采样帧（20% / 50% / 80% 处，避开首尾黑屏/转场）。
    3. 循环读取单帧并在内存中直接调用 detect_chat_frame，一旦识别出 "wechat" 或 "qq" 立即退出并返回。

    Args:
        video_path: 视频文件路径
        debug: 是否开启调试模式（打印视频元信息、抽帧进度与每帧得分）

    Returns:
        "wechat" | "qq" | "other"
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"无法读取视频文件: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")

    try:
        # 1. 读取视频信息
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = (total_frames / fps) if (fps > 0 and total_frames > 0) else 0.0

        if debug:
            print(
                f"[DEBUG] 视频信息: {os.path.basename(video_path)} | "
                f"resolution={width}x{height}, total_frames={total_frames}, "
                f"fps={fps:.2f}, duration={duration:.2f}s"
            )

        # 2. 根据视频信息确定 3 个采样帧索引
        if total_frames >= 5:
            sample_indices = sorted({
                int(total_frames * 0.2),
                int(total_frames * 0.5),
                int(total_frames * 0.8),
            })
        elif total_frames > 0:
            sample_indices = list(range(min(3, total_frames)))
        else:
            # 某些流媒体封装无法提前获取总帧数，回退为顺序读取前 3 帧
            sample_indices = []

        video_stem, _ = os.path.splitext(video_path)

        # 3. 逐帧抽取、内存识别、命中即停
        if sample_indices:
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    if debug:
                        print(f"[DEBUG] 跳过无法读取的帧 index={idx}")
                    continue

                debug_img = f"{video_stem}_frame_{idx}_debug.png" if debug else None
                pred = detect_chat_app(
                    frame,
                    debug=debug,
                    source_name=f"{os.path.basename(video_path)}#frame_{idx}",
                    debug_save_path=debug_img,
                )
                if pred in ("wechat", "qq"):
                    if on_chat_match is not None:
                        on_chat_match(frame)
                    if debug:
                        print(f"[DEBUG] 第 {idx} 帧命中 {pred}，提前退出识别")
                    return pred
        else:
            for seq in range(3):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                debug_img = f"{video_stem}_seq_{seq}_debug.png" if debug else None
                pred = detect_chat_app(
                    frame,
                    debug=debug,
                    source_name=f"{os.path.basename(video_path)}#seq_{seq}",
                    debug_save_path=debug_img,
                )
                if pred in ("wechat", "qq"):
                    if on_chat_match is not None:
                        on_chat_match(frame)
                    if debug:
                        print(f"[DEBUG] 顺序第 {seq} 帧命中 {pred}，提前退出识别")
                    return pred

        return "other"
    finally:
        cap.release()


def classify_video(video_path: str, debug: bool = False) -> Classification:
    """Adapt the chat-app detector result to the video pipeline contract."""
    ui_bounds: dict[str, float] = {}

    def capture_ui_bounds(frame: object) -> None:
        try:
            ui_bounds.update(calculate_chat_ui_bounds(frame))
        except Exception as exc:
            if debug:
                logger.debug("Could not calculate chat UI bounds: {}", exc)

    detected_platform = detect_chat_video(
        video_path,
        debug=debug,
        on_chat_match=capture_ui_bounds,
    )
    if detected_platform in {"wechat", "qq"}:
        top_ratio = ui_bounds.get("top_ratio")
        bottom_ratio = ui_bounds.get("bottom_ratio")
        return Classification(
            "CHAT",
            detected_platform.upper(),
            1.0,
            f"Detected {detected_platform.upper()} chat interface in sampled video frames.",
            "chat_screenshot_detector",
            chat_top_ratio=top_ratio,
            search_bottom_ratio=(1.0 - bottom_ratio) if bottom_ratio is not None else None,
        )
    return Classification(
        "NON_CHAT",
        "UNKNOWN",
        0.0,
        "No supported chat interface was detected in sampled video frames.",
        "chat_screenshot_detector",
    )


if __name__ == "__main__":
    print(detect_chat_video(
        video_path=r"F:\video_ocr\1a9d9ac108c782ffaaab5ba928e4039f.mp4",
        debug=True
    ))
