import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional


@dataclass
class KeyframeItem:
    frame_idx: int
    timestamp_ms: float
    image: np.ndarray
    sharpness: float


def compute_sharpness(gray_roi: np.ndarray) -> float:
    """拉普拉斯方差评估清晰度，过滤高速滑动造成的运动模糊帧"""
    return float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())


def extract_roi(frame: np.ndarray, top_ratio: float = 0.12, bottom_ratio: float = 0.88) -> np.ndarray:
    """裁剪聊天主区域，排除状态栏时间跳变和输入栏光标干扰"""
    h = frame.shape[0]
    y1, y2 = int(h * top_ratio), int(h * bottom_ratio)
    return frame[y1:y2, :]


def estimate_vertical_shift(
    prev_gray_roi: np.ndarray,
    curr_gray_roi: np.ndarray,
    scale: float = 0.5,
) -> Tuple[Optional[int], float]:
    """
    通过双条带模板匹配计算相对上一关键帧的垂直位移 delta_y（还原到原图 ROI 尺度）
    返回: (delta_y, confidence)
      - delta_y > 0 表示页面向上滚动（新消息从底部进入）
      - delta_y < 0 表示页面向下滚动（回看顶部历史消息）
      - delta_y is None 表示跨度过大或界面突变，无法匹配
    """
    if scale != 1.0:
        prev_small = cv2.resize(prev_gray_roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_gray_roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        prev_small, curr_small = prev_gray_roi, curr_gray_roi

    h, w = prev_small.shape
    strip_h = max(24, int(h * 0.16))
    # 去掉左右边缘头像/滚动条微扰，取中间 80% 宽度
    x1, x2 = int(w * 0.10), int(w * 0.90)

    # 分别取中下部条带（检测向上滑）和中上部条带（检测向下滑）
    candidates = [
        ("down_to_up", int(h * 0.62)),
        ("up_to_down", int(h * 0.22)),
    ]

    best_conf = -1.0
    best_dy = None

    for _, y_ref in candidates:
        templ = prev_small[y_ref : y_ref + strip_h, x1:x2]
        res = cv2.matchTemplate(curr_small[:, x1:x2], templ, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_conf:
            best_conf = max_val
            # 原位置 y_ref 移动到了 max_loc[1]；页面上滑时 y 变小，故 delta_y = y_ref - max_loc[1]
            best_dy = int((y_ref - max_loc[1]) / scale)

    if best_conf < 0.72:
        return None, best_conf
    return best_dy, best_conf


def extract_coherent_keyframes(
    video_path: str,
    output_dir: str,
    base_fps: float = 5.0,
    min_shift_ratio: float = 0.35,   # 至少滑动 35% ROI 高度才出新帧
    max_shift_ratio: float = 0.75,   # 超过 75% ROI 高度则认为过快，触发回溯补帧
    use_lossless_png: bool = True,
) -> List[Path]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / base_fps)))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_files: List[Path] = []
    last_saved: Optional[KeyframeItem] = None
    last_saved_gray_roi: Optional[np.ndarray] = None
    best_candidate: Optional[KeyframeItem] = None

    def save_frame(item: KeyframeItem) -> Path:
        ext = "png" if use_lossless_png else "jpg"
        file_path = out_path / f"kf_{item.frame_idx:06d}_{int(item.timestamp_ms):08d}ms.{ext}"
        if use_lossless_png:
            # 压缩等级 3 兼顾速度与无损画质，文字边缘零伪影
            cv2.imwrite(str(file_path), item.image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            cv2.imwrite(str(file_path), item.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved_files.append(file_path)
        return file_path

    def backfill_interval(start_idx: int, end_idx: int) -> None:
        """当 5 FPS 步长内发生超高速甩屏时，按逐帧回溯补齐中间连贯帧"""
        nonlocal last_saved, last_saved_gray_roi
        temp_cap = cv2.VideoCapture(video_path)
        temp_cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx + 1)
        for idx in range(start_idx + 1, end_idx):
            ret, frm = temp_cap.read()
            if not ret:
                break
            roi = cv2.cvtColor(extract_roi(frm), cv2.COLOR_BGR2GRAY)
            dy, conf = estimate_vertical_shift(last_saved_gray_roi, roi)
            h_roi = roi.shape[0]
            if dy is not None and abs(dy) >= h_roi * min_shift_ratio:
                ts = temp_cap.get(cv2.CAP_PROP_POS_MSEC)
                item = KeyframeItem(idx, ts, frm, compute_sharpness(roi))
                save_frame(item)
                last_saved = item
                last_saved_gray_roi = roi
        temp_cap.release()

    frame_idx = 0
    while True:
        grabbed = cap.grab()
        if not grabbed:
            break

        if frame_idx % step == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break

            ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            gray_roi = cv2.cvtColor(extract_roi(frame), cv2.COLOR_BGR2GRAY)
            h_roi = gray_roi.shape[0]
            sharp = compute_sharpness(gray_roi)

            if last_saved is None:
                last_saved = KeyframeItem(frame_idx, ts_ms, frame, sharp)
                last_saved_gray_roi = gray_roi
                save_frame(last_saved)
                frame_idx += 1
                continue

            dy, conf = estimate_vertical_shift(last_saved_gray_roi, gray_roi)

            # 情况 A：发生超高速甩屏或跨屏断层 -> 回溯补帧
            if dy is None or abs(dy) > h_roi * max_shift_ratio:
                if best_candidate is not None:
                    save_frame(best_candidate)
                    last_saved = best_candidate
                    last_saved_gray_roi = cv2.cvtColor(extract_roi(best_candidate.image), cv2.COLOR_BGR2GRAY)
                    best_candidate = None
                backfill_interval(last_saved.frame_idx, frame_idx)
                # 补帧后重新对齐当前帧
                dy, _ = estimate_vertical_shift(last_saved_gray_roi, gray_roi)
                if dy is None or abs(dy) >= h_roi * min_shift_ratio:
                    last_saved = KeyframeItem(frame_idx, ts_ms, frame, sharp)
                    last_saved_gray_roi = gray_roi
                    save_frame(last_saved)

            # 情况 B：处于理想连贯推进区间（35% ~ 75% 视口高度）-> 择优保留最清晰帧
            elif abs(dy) >= h_roi * min_shift_ratio:
                curr_item = KeyframeItem(frame_idx, ts_ms, frame, sharp)
                if best_candidate is None or curr_item.sharpness > best_candidate.sharpness:
                    best_candidate = curr_item
                # 当位移接近上限时落盘当前窗口最清晰帧
                if abs(dy) >= h_roi * (max_shift_ratio * 0.85):
                    save_frame(best_candidate)
                    last_saved = best_candidate
                    last_saved_gray_roi = cv2.cvtColor(extract_roi(best_candidate.image), cv2.COLOR_BGR2GRAY)
                    best_candidate = None

        frame_idx += 1

    # 收尾：别忘了最后一个滑动窗口里的候选帧
    if best_candidate is not None:
        save_frame(best_candidate)

    cap.release()
    return saved_files


if __name__ == "__main__":
    extract_coherent_keyframes(video_path=r"F:\video_ocr\1a9d9ac108c782ffaaab5ba928e4039f.mp4", output_dir=r"F:\video_ocr\artifacts\testocr\videotest")
