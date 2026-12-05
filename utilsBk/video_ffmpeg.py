import logging
import statistics
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class KeyframeItem:
    idx: int
    timestamp_sec: float
    image: np.ndarray
    sharpness: float
    low_sharpness: bool = False
    from_backfill: bool = False


@dataclass
class ExtractionSummary:
    processed_frames: int = 0
    saved_keyframes: int = 0
    backfilled_frames: int = 0
    low_sharpness_fallbacks: int = 0
    baseline_sharpness: float = 0.0
    saved_paths: List[Path] = field(default_factory=list)
    records: List[dict] = field(default_factory=list)


def _iter_bmp_pipe(cmd: List[str]) -> Iterator[Tuple[int, np.ndarray]]:
    """从 FFmpeg image2pipe(bmp) 管道逐帧读取无损 BGR 图像，避免中间 JPEG 压缩损失。"""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=10 * 1024 * 1024,
    )
    assert proc.stdout is not None and proc.stderr is not None

    idx = 0
    try:
        while True:
            header = proc.stdout.read(6)
            if len(header) < 6:
                break
            if header[:2] != b"BM":
                raise RuntimeError("FFmpeg 管道输出流同步异常，非有效 BMP 头")

            file_size = struct.unpack("<I", header[2:6])[0]
            payload_len = file_size - 6
            if payload_len <= 0:
                raise RuntimeError(f"异常 BMP 帧大小: {file_size}")

            rest = proc.stdout.read(payload_len)
            if len(rest) < payload_len:
                break

            buf = np.frombuffer(header + rest, dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is not None:
                yield idx, frame
                idx += 1
    finally:
        proc.stdout.close()
        err_msg = proc.stderr.read().decode("utf-8", errors="ignore").strip()
        proc.stderr.close()
        ret_code = proc.wait()
        if ret_code != 0 and err_msg:
            logger.warning("FFmpeg 管道退出码 %s: %s", ret_code, err_msg)


def iter_ffmpeg_lossless_frames(
    video_path: str,
    fps: float = 10.0,
) -> Iterator[Tuple[int, float, np.ndarray]]:
    """按固定采样率从 FFmpeg 无损管道读取内存帧，返回 (frame_idx, timestamp_sec, bgr_image)。"""
    cmd = [
        "ffmpeg",
        "-i",
        video_path,
        "-vf",
        f"fps={fps}",
        "-c:v",
        "bmp",
        "-f",
        "image2pipe",
        "-v",
        "error",
        "-",
    ]
    for idx, frame in _iter_bmp_pipe(cmd):
        yield idx, idx / fps, frame


def iter_ffmpeg_interval_native_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    仅在局部时间区间 [start_sec, end_sec] 内按原视频帧率（不降帧）抽取无损帧，
    用于 10 FPS 间隔内发生超高速甩屏时的局部回溯补齐。
    """
    duration = max(0.05, end_sec - start_sec)
    seek_pre = max(0.0, start_sec - 0.5)
    offset = max(0.0, start_sec - seek_pre)

    cmd = [
        "ffmpeg",
        "-ss",
        f"{seek_pre:.3f}",
        "-i",
        video_path,
        "-ss",
        f"{offset:.3f}",
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "bmp",
        "-f",
        "image2pipe",
        "-v",
        "error",
        "-",
    ]
    yield from _iter_bmp_pipe(cmd)


def extract_roi(
    frame: np.ndarray,
    top_ratio: float = 0.12,
    bottom_ratio: float = 0.88,
) -> np.ndarray:
    """裁剪聊天主区域，排除顶部状态栏和底部输入栏干扰。"""
    h = frame.shape[0]
    y1 = max(0, int(h * top_ratio))
    y2 = min(h, int(h * bottom_ratio))
    if y2 <= y1:
        return frame
    return frame[y1:y2, :]


def compute_sharpness(gray_roi: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())


def estimate_vertical_shift(
    prev_gray_roi: np.ndarray,
    curr_gray_roi: np.ndarray,
    scale: float = 0.5,
    min_confidence: float = 0.72,
) -> Tuple[Optional[int], float]:
    """
    通过双条带模板匹配计算相对上一关键帧的垂直像素位移 delta_y。
    返回 (delta_y, confidence)，匹配失败返回 (None, best_conf)。
    """
    if scale != 1.0:
        prev_s = cv2.resize(prev_gray_roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        curr_s = cv2.resize(curr_gray_roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        prev_s, curr_s = prev_gray_roi, curr_gray_roi

    h, w = prev_s.shape
    strip_h = max(24, int(h * 0.16))
    x1, x2 = int(w * 0.10), int(w * 0.90)
    if x2 <= x1 or h <= strip_h + 4:
        return None, 0.0

    best_conf = -1.0
    best_dy = None
    for y_ref in (int(h * 0.62), int(h * 0.22)):
        if y_ref + strip_h > h:
            continue
        templ = prev_s[y_ref : y_ref + strip_h, x1:x2]
        res = cv2.matchTemplate(curr_s[:, x1:x2], templ, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_conf:
            best_conf = float(max_val)
            best_dy = int((y_ref - max_loc[1]) / scale)

    if best_conf < min_confidence:
        return None, best_conf
    return best_dy, best_conf


def extract_coherent_keyframes_ffmpeg(
    video_path: str,
    output_dir: str,
    sample_fps: float = 10.0,
    min_shift_ratio: float = 0.35,
    max_shift_ratio: float = 0.70,
    blur_ratio_threshold: float = 0.45,
    max_blur_wait_frames: int = 2,
    enable_backfill: bool = True,
    max_backfill_span_sec: float = 2.0,
    debug: bool = False,
) -> ExtractionSummary:
    """
    基于 FFmpeg 无损管道的连贯聊天关键帧提取：
    - 10 FPS 内存扫描，不落盘中间帧
    - 动态清晰度基线过滤模糊过渡帧（仅在无清晰替代时兜底并打标）
    - 匹配失败/超高速甩屏时，局部回溯原视频帧率补齐断层
    - 强制校验 cv2.imwrite 写入结果
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary = ExtractionSummary()
    sharpness_samples: List[float] = []

    def debug_log(event: str, **fields: object) -> None:
        if not debug:
            return
        details = " ".join(f"{key}={value}" for key, value in fields.items())
        print(f"[video_ffmpeg] {event}" + (f" {details}" if details else ""))

    last_saved: Optional[KeyframeItem] = None
    last_saved_roi: Optional[np.ndarray] = None
    best_candidate: Optional[KeyframeItem] = None
    last_valid_frame: Optional[KeyframeItem] = None
    pending_recovery_frames: int = 0

    def get_baseline_sharpness(current_val: float) -> float:
        if len(sharpness_samples) < 3:
            return current_val
        return statistics.median(sharpness_samples[-30:])

    def is_blurry(sharpness_val: float) -> bool:
        if len(sharpness_samples) < 5:
            return False
        baseline = statistics.median(sharpness_samples[-30:])
        return sharpness_val < baseline * blur_ratio_threshold

    def save_png(item: KeyframeItem) -> Path:
        p = out_path / (
            f"frame_{item.idx:08d}_{item.timestamp_sec:010.3f}s.png"
        )
        ok = cv2.imwrite(str(p), item.image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise IOError(f"关键帧 PNG 写入失败: {p}")

        summary.saved_paths.append(p)
        summary.saved_keyframes += 1
        if item.from_backfill:
            summary.backfilled_frames += 1
        if item.low_sharpness:
            summary.low_sharpness_fallbacks += 1

        summary.records.append(
            {
                "frame_idx": item.idx,
                "timestamp_sec": round(item.timestamp_sec, 3),
                "path": str(p),
                "sharpness": round(item.sharpness, 2),
                "low_sharpness": item.low_sharpness,
                "from_backfill": item.from_backfill,
            }
        )
        debug_log(
            "saved",
            frame_idx=item.idx,
            time_sec=f"{item.timestamp_sec:.3f}",
            sharpness=f"{item.sharpness:.2f}",
            low_sharpness=item.low_sharpness,
            from_backfill=item.from_backfill,
            path=p,
        )
        return p

    def commit_item(item: KeyframeItem, roi_gray: Optional[np.ndarray] = None) -> None:
        nonlocal last_saved, last_saved_roi, best_candidate
        save_png(item)
        last_saved = item
        last_saved_roi = (
            roi_gray if roi_gray is not None else cv2.cvtColor(extract_roi(item.image), cv2.COLOR_BGR2GRAY)
        )
        best_candidate = None
        debug_log(
            "committed",
            frame_idx=item.idx,
            time_sec=f"{item.timestamp_sec:.3f}",
            low_sharpness=item.low_sharpness,
            from_backfill=item.from_backfill,
        )

    def try_backfill(start_sec: float, end_sec: float) -> None:
        """在 [start_sec, end_sec] 区间用原视频帧率局部补帧，填补超快滑动断层。"""
        nonlocal last_saved, last_saved_roi
        if not enable_backfill or last_saved_roi is None:
            debug_log(
                "backfill_skipped",
                reason="disabled" if not enable_backfill else "no_saved_anchor",
            )
            return
        span = end_sec - start_sec
        if span <= 0.05 or span > max_backfill_span_sec:
            debug_log(
                "backfill_skipped",
                reason="span_out_of_range",
                start_sec=f"{start_sec:.3f}",
                end_sec=f"{end_sec:.3f}",
                span_sec=f"{span:.3f}",
                max_span_sec=f"{max_backfill_span_sec:.3f}",
            )
            return

        debug_log(
            "backfill_started",
            start_sec=f"{start_sec:.3f}",
            end_sec=f"{end_sec:.3f}",
            span_sec=f"{span:.3f}",
        )
        bf_best: Optional[KeyframeItem] = None
        bf_best_roi: Optional[np.ndarray] = None

        for bf_idx, bf_img in iter_ffmpeg_interval_native_frames(video_path, start_sec, end_sec):
            bf_roi = cv2.cvtColor(extract_roi(bf_img), cv2.COLOR_BGR2GRAY)
            h_r = bf_roi.shape[0]
            bf_sharp = compute_sharpness(bf_roi)
            bf_blur = is_blurry(bf_sharp)
            dy, confidence = estimate_vertical_shift(last_saved_roi, bf_roi)
            debug_log(
                "backfill_frame",
                frame_idx=bf_idx,
                shift=dy,
                confidence=f"{confidence:.3f}",
                sharpness=f"{bf_sharp:.2f}",
                blurry=bf_blur,
            )

            est_ts = start_sec + (bf_idx / 30.0)
            bf_item = KeyframeItem(
                idx=last_saved.idx * 100 + bf_idx + 1,
                timestamp_sec=min(end_sec, est_ts),
                image=bf_img,
                sharpness=bf_sharp,
                low_sharpness=bf_blur,
                from_backfill=True,
            )

            if dy is not None and abs(dy) >= h_r * min_shift_ratio:
                if not bf_blur:
                    if bf_best is None or bf_item.sharpness > bf_best.sharpness:
                        bf_best = bf_item
                        bf_best_roi = bf_roi
                        debug_log(
                            "backfill_candidate",
                            frame_idx=bf_item.idx,
                            sharpness=f"{bf_item.sharpness:.2f}",
                        )
                if abs(dy) >= h_r * max_shift_ratio and bf_best is not None:
                    commit_item(bf_best, bf_best_roi)
                    bf_best = None
                    bf_best_roi = None

        if bf_best is not None:
            commit_item(bf_best, bf_best_roi)
        else:
            debug_log("backfill_finished", result="no_clear_candidate")

    debug_log(
        "started",
        video=video_path,
        output=out_path,
        sample_fps=sample_fps,
        min_shift_ratio=min_shift_ratio,
        max_shift_ratio=max_shift_ratio,
        blur_ratio_threshold=blur_ratio_threshold,
        max_blur_wait_frames=max_blur_wait_frames,
        enable_backfill=enable_backfill,
        max_backfill_span_sec=max_backfill_span_sec,
    )
    for idx, ts_sec, frame in iter_ffmpeg_lossless_frames(video_path, fps=sample_fps):
        summary.processed_frames += 1
        gray_roi = cv2.cvtColor(extract_roi(frame), cv2.COLOR_BGR2GRAY)
        h_roi = gray_roi.shape[0]
        sharp = compute_sharpness(gray_roi)

        blurry = is_blurry(sharp)
        if not blurry:
            sharpness_samples.append(sharp)
        baseline = statistics.median(sharpness_samples[-30:]) if sharpness_samples else 0.0
        debug_log(
            "sample",
            sample_idx=idx,
            time_sec=f"{ts_sec:.3f}",
            sharpness=f"{sharp:.2f}",
            baseline_sharpness=f"{baseline:.2f}",
            blurry=blurry,
            pending_blur_frames=pending_recovery_frames,
        )

        curr_item = KeyframeItem(
            idx=idx,
            timestamp_sec=ts_sec,
            image=frame,
            sharpness=sharp,
            low_sharpness=blurry,
        )

        if last_saved is None:
            debug_log("decision", action="save_initial_frame", frame_idx=idx)
            commit_item(curr_item, gray_roi)
            last_valid_frame = curr_item
            continue

        dy, confidence = estimate_vertical_shift(last_saved_roi, gray_roi)
        debug_log(
            "match",
            sample_idx=idx,
            anchor_frame=last_saved.idx,
            shift=dy,
            confidence=f"{confidence:.3f}",
        )

        # 分支 1：匹配失败或位移过大（超快甩屏 / 界面切换）
        if dy is None or abs(dy) > h_roi * max_shift_ratio:
            debug_log(
                "decision",
                action="recover",
                reason="unresolved_match" if dy is None else "large_shift",
                sample_idx=idx,
            )
            if best_candidate is not None and best_candidate.idx != last_saved.idx:
                debug_log("recovery_anchor", source="best_candidate", frame_idx=best_candidate.idx)
                commit_item(best_candidate)
            elif (
                last_valid_frame is not None
                and last_valid_frame.idx != last_saved.idx
                and not last_valid_frame.low_sharpness
            ):
                debug_log("recovery_anchor", source="last_valid_frame", frame_idx=last_valid_frame.idx)
                commit_item(last_valid_frame)

            # 尝试用原视频帧率回溯区间 [last_saved.timestamp_sec, ts_sec]
            try_backfill(last_saved.timestamp_sec, ts_sec)

            # 重新评估当前帧相对最新关键帧的位移
            dy_retry, retry_confidence = estimate_vertical_shift(last_saved_roi, gray_roi)
            debug_log(
                "recovery_retry",
                shift=dy_retry,
                confidence=f"{retry_confidence:.3f}",
            )
            if dy_retry is None or abs(dy_retry) >= h_roi * min_shift_ratio:
                # 若当前帧本身模糊，允许最多向后等 max_blur_wait_frames 帧看是否停稳
                if blurry and pending_recovery_frames < max_blur_wait_frames:
                    pending_recovery_frames += 1
                    debug_log(
                        "decision",
                        action="wait_for_clear_frame",
                        frame_idx=idx,
                        pending_blur_frames=pending_recovery_frames,
                    )
                else:
                    pending_recovery_frames = 0
                    debug_log("decision", action="save_recovery_frame", frame_idx=idx)
                    commit_item(curr_item, gray_roi)
            else:
                pending_recovery_frames = 0
                debug_log("decision", action="skip_recovery_frame", frame_idx=idx)

        # 分支 2：处于理想连贯区间（35% ~ 70% 视口高度）
        elif abs(dy) >= h_roi * min_shift_ratio:
            pending_recovery_frames = 0
            # 优先收集清晰帧；仅当没有清晰候选时才暂存当前帧
            if not blurry:
                if best_candidate is None or best_candidate.low_sharpness or curr_item.sharpness > best_candidate.sharpness:
                    best_candidate = curr_item
                    debug_log(
                        "candidate_selected",
                        frame_idx=idx,
                        sharpness=f"{sharp:.2f}",
                        low_sharpness=False,
                    )
            elif best_candidate is None:
                best_candidate = curr_item
                debug_log(
                    "candidate_selected",
                    frame_idx=idx,
                    sharpness=f"{sharp:.2f}",
                    low_sharpness=True,
                )

            if abs(dy) >= h_roi * (max_shift_ratio * 0.9) and best_candidate is not None:
                # 若候选仍模糊且尚未超过等待上限，再多看一帧清晰帧
                if best_candidate.low_sharpness and pending_recovery_frames < max_blur_wait_frames:
                    pending_recovery_frames += 1
                    debug_log(
                        "decision",
                        action="wait_for_clear_candidate",
                        frame_idx=best_candidate.idx,
                        pending_blur_frames=pending_recovery_frames,
                    )
                else:
                    pending_recovery_frames = 0
                    debug_log("decision", action="commit_candidate", frame_idx=best_candidate.idx)
                    commit_item(best_candidate)

        else:
            # 位移较小，若当前帧比之前的模糊恢复帧更清晰，可用于刷新 last_valid_frame
            pending_recovery_frames = 0
            debug_log("decision", action="skip_below_shift_threshold", frame_idx=idx)

        last_valid_frame = curr_item

    if best_candidate is not None and (last_saved is None or best_candidate.idx != last_saved.idx):
        debug_log("decision", action="flush_final_candidate", frame_idx=best_candidate.idx)
        commit_item(best_candidate)

    if sharpness_samples:
        summary.baseline_sharpness = round(statistics.median(sharpness_samples), 2)

    debug_log(
        "finished",
        processed_frames=summary.processed_frames,
        saved_keyframes=summary.saved_keyframes,
        backfilled_frames=summary.backfilled_frames,
        low_sharpness_fallbacks=summary.low_sharpness_fallbacks,
        baseline_sharpness=f"{summary.baseline_sharpness:.2f}",
        output=out_path,
    )
    return summary


if __name__ == "__main__":
    extract_coherent_keyframes_ffmpeg(video_path=r"F:\video_ocr\1a9d9ac108c782ffaaab5ba928e4039f.mp4", output_dir=r"F:\video_ocr\artifacts\testocr\ffmpegvideotest1", debug=True)
