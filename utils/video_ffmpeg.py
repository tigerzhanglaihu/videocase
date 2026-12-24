import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger


_PTS_RE = re.compile(r"pts_time:([+-]?\d+(?:\.\d+)?|N/A)")
_FRAME_RE = re.compile(r" n:\s*(\d+).*?pts_time:([+-]?\d+(?:\.\d+)?|N/A)")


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
    native_fps: float = 0.0
    baseline_sharpness: float = 0.0
    saved_paths: List[Path] = field(default_factory=list)
    records: List[dict] = field(default_factory=list)


def _probe_video_fps(video_path: str, default_fps: float = 30.0) -> float:
    """读取平均帧率；该值只作为兜底，不用于替代 VFR 逐帧 PTS。"""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            values = []
            for raw in res.stdout.splitlines():
                raw = raw.strip()
                if not raw or raw == "0/0":
                    continue
                try:
                    if "/" in raw:
                        num, den = map(float, raw.split("/", 1))
                        value = num / den if den else 0
                    else:
                        value = float(raw)
                    if value > 0:
                        values.append(value)
                except ValueError:
                    continue
            if values:
                # avg_frame_rate 通常先输出；保留其优先级。
                return values[0]
    except Exception as exc:
        logger.warning("ffprobe 读取帧率失败，使用默认值 {}: {}", default_fps, exc)
    return default_fps


def _iter_bmp_pipe(
    cmd: List[str],
    parse_pts: bool = False,
    pts_timeout: float = 2.0,
) -> Iterator[Tuple[int, np.ndarray, Optional[float]]]:
    """
    读取 image2pipe BMP。PTS 按 showinfo 的 n 与输出帧序号关联，
    不再使用“stderr 当前已到达多少条”这种存在竞争条件的列表索引。
    """
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        bufsize=10 * 1024 * 1024,
    )
    assert proc.stdout is not None and proc.stderr is not None

    condition = threading.Condition()
    pts_by_n: dict[int, float] = {}
    stderr_tail: List[str] = []
    stderr_done = False

    def drain_stderr() -> None:
        nonlocal stderr_done
        assert proc.stderr is not None
        try:
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                stderr_tail.append(line)
                if len(stderr_tail) > 30:
                    del stderr_tail[:-30]
                if parse_pts:
                    match = _FRAME_RE.search(line)
                    if match and match.group(2) != "N/A":
                        with condition:
                            pts_by_n[int(match.group(1))] = float(match.group(2))
                            condition.notify_all()
        finally:
            with condition:
                stderr_done = True
                condition.notify_all()

    thread = threading.Thread(target=drain_stderr, daemon=True)
    thread.start()
    idx = 0
    try:
        while True:
            header = proc.stdout.read(6)
            if not header:
                break
            if len(header) != 6:
                raise RuntimeError("FFmpeg BMP 管道头部不完整")
            if header[:2] != b"BM":
                raise RuntimeError("FFmpeg 管道输出流同步异常，非有效 BMP 头")
            file_size = int.from_bytes(header[2:6], "little")
            payload_len = file_size - 6
            if payload_len <= 0 or payload_len > 500 * 1024 * 1024:
                raise RuntimeError(f"异常 BMP 帧大小: {file_size}")
            rest = proc.stdout.read(payload_len)
            if len(rest) != payload_len:
                raise RuntimeError("FFmpeg BMP 帧数据不完整")
            frame = cv2.imdecode(np.frombuffer(header + rest, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"第 {idx} 帧 BMP 解码失败")

            pts = None
            if parse_pts:
                deadline = time.monotonic() + pts_timeout
                with condition:
                    while idx not in pts_by_n and not stderr_done:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        condition.wait(remaining)
                    pts = pts_by_n.pop(idx, None)
            yield idx, frame, pts
            idx += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        thread.join(timeout=5)
        if proc.stderr:
            proc.stderr.close()
        if proc.poll() is None:
            proc.terminate()
        return_code = proc.wait()
        if return_code and stderr_tail:
            logger.warning("FFmpeg 退出码 {}: {}", return_code, "\n".join(stderr_tail[-8:]))


def iter_ffmpeg_lossless_frames(
    video_path: str,
    fps: float = 10.0,
) -> Iterator[Tuple[int, float, np.ndarray]]:
    """固定采样率扫描；showinfo 位于 fps 滤镜之后，时间戳对应实际输出采样帧。"""
    if fps <= 0:
        raise ValueError("fps 必须大于 0")
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
        "-i", video_path, "-vf", f"fps={fps},showinfo",
        "-an", "-sn", "-dn", "-c:v", "bmp", "-f", "image2pipe", "-",
    ]
    for idx, frame, pts in _iter_bmp_pipe(cmd, parse_pts=True):
        # fps 滤镜输出时间戳是视频时间轴上的采样时刻；缺失时才按采样率估算。
        yield idx, pts if pts is not None else idx / fps, frame


def iter_ffmpeg_interval_native_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    native_fps: float = 30.0,
) -> Iterator[Tuple[int, float, np.ndarray]]:
    """
    局部按源帧率解码。输入 seek 后通过 setpts 将片段时间归零，
    showinfo 的 PTS 因而是片段相对时间，再加 start_sec 得到视频时间。
    """
    if end_sec <= start_sec:
        return
    duration = end_sec - start_sec
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
        "-ss", f"{max(0.0, start_sec):.6f}", "-i", video_path,
        "-t", f"{duration:.6f}",
        "-vf", "setpts=PTS-STARTPTS,showinfo",
        "-an", "-sn", "-dn", "-vsync", "0",
        "-c:v", "bmp", "-f", "image2pipe", "-",
    ]
    safe_fps = native_fps if native_fps > 0 else 30.0
    previous_ts = -1.0
    for idx, frame, pts_rel in _iter_bmp_pipe(cmd, parse_pts=True):
        ts = start_sec + (pts_rel if pts_rel is not None else idx / safe_fps)
        # 补采区间为 [start_sec, end_sec)，不能把越界帧改成下一块或主采帧的时间。
        if not start_sec <= ts < end_sec:
            continue
        if ts + 1e-6 < previous_ts:
            logger.warning("补采 PTS 倒序，跳过帧 idx={} ts={:.6f}", idx, ts)
            continue
        previous_ts = ts
        yield idx, ts, frame


def extract_roi(
    frame: np.ndarray,
    top_ratio: float = 0.12,
    bottom_ratio: float = 0.88,
) -> np.ndarray:
    h = frame.shape[0]
    y1 = max(0, int(h * top_ratio))
    y2 = min(h, int(h * bottom_ratio))
    return frame[y1:y2, :] if y2 > y1 else frame


def compute_sharpness(gray_roi: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())


def _match_strip(
    prev_s: np.ndarray,
    curr_s: np.ndarray,
    y_ref: int,
    strip_h: int,
    x1: int,
    x2: int,
) -> Tuple[Optional[int], float, float]:
    h = prev_s.shape[0]
    if y_ref < 0 or y_ref + strip_h > h:
        return None, -1.0, 0.0
    template = prev_s[y_ref:y_ref + strip_h, x1:x2]
    # 低纹理模板的相关系数没有判别力，不能当成有效匹配。
    texture = float(template.std()) if template.size else 0.0
    if texture < 2.0:
        return None, -1.0, 0.0
    result = cv2.matchTemplate(curr_s[:, x1:x2], template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    dy = int(round((y_ref - max_loc[1])))
    return dy, float(max_val), texture


def estimate_vertical_shift(
    prev_gray_roi: np.ndarray,
    curr_gray_roi: np.ndarray,
    scale: float = 0.5,
    min_confidence: float = 0.72,
) -> Tuple[Optional[int], float]:
    """
    内容上移时匹配上一帧底部两条带，下移时匹配顶部两条带。
    两条带和重叠正文均须匹配。返回原图 ROI 的 dy，上移为正。
    """
    if prev_gray_roi.shape != curr_gray_roi.shape or prev_gray_roi.ndim != 2:
        return None, 0.0
    if scale <= 0:
        raise ValueError("scale 必须大于 0")
    if not prev_gray_roi.size:
        return None, 0.0
    if np.array_equal(prev_gray_roi, curr_gray_roi):
        return 0, 1.0
    if scale != 1.0:
        # 只缩放宽度，保留逐行位移，避免奇数像素滚动时上下两行混合。
        height, width = prev_gray_roi.shape
        size = (max(1, round(width * scale)), height)
        prev_s = cv2.resize(prev_gray_roi, size, interpolation=cv2.INTER_AREA)
        curr_s = cv2.resize(curr_gray_roi, size, interpolation=cv2.INTER_AREA)
    else:
        prev_s, curr_s = prev_gray_roi, curr_gray_roi

    h, w = prev_s.shape
    # 每组两条带均位于同一侧的 30% 内，滚动 70% 后仍完整可见。
    strip_h = max(8, int(h * 0.11))
    edge, inner = int(h * 0.02), int(h * 0.16)
    x1, x2 = int(w * 0.10), int(w * 0.90)
    if x2 <= x1 or inner < edge + strip_h or inner + strip_h > h * 0.30:
        return None, 0.0

    candidates = []
    for sign, y1, y2 in ((1, h - edge - strip_h, h - inner - strip_h), (-1, edge, inner)):
        dy1, conf1, _ = _match_strip(prev_s, curr_s, y1, strip_h, x1, x2)
        if dy1 is None or sign * dy1 < 0 or conf1 < min_confidence:
            continue
        dy2, conf2, _ = _match_strip(prev_s, curr_s, y2, strip_h, x1, x2)
        if dy2 is None or sign * dy2 < 0 or conf2 < min_confidence:
            continue
        if abs(dy1 - dy2) > max(2, int(h * 0.01)):
            continue
        # 用整段重叠区消除相似气泡、重复头像造成的局部误匹配。
        dy = round((dy1 + dy2) / 2)
        overlap = h - abs(dy)
        prev_y, curr_y = max(0, dy), max(0, -dy)
        left = prev_s[prev_y:prev_y + overlap, x1:x2]
        right = curr_s[curr_y:curr_y + overlap, x1:x2]
        agreement = float(cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0])
        if agreement >= min_confidence:
            candidates.append((min(conf1, conf2, agreement), dy))
    if not candidates:
        return None, 0.0
    candidates.sort(reverse=True)
    score, shift = candidates[0]
    if len(candidates) == 2 and abs(shift - candidates[1][1]) > 2 and score - candidates[1][0] < 0.03:
        return None, score
    return shift, score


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
    allow_blur_backfill_fallback: bool = True,
    debug: bool = False,
) -> ExtractionSummary:
    """
    按空间滚动选择聊天关键帧。
    保持原有函数签名、参数及 ExtractionSummary 输出结构。
    """
    if sample_fps <= 0:
        raise ValueError("sample_fps 必须大于 0")
    if not 0 < min_shift_ratio < max_shift_ratio <= 1:
        raise ValueError("位移阈值必须满足 0 < min_shift_ratio < max_shift_ratio <= 1")
    if max_backfill_span_sec <= 0:
        raise ValueError("max_backfill_span_sec 必须大于 0")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # 避免复用目录时旧结果混入本次输出；只清理本模块生成的命名文件。
    for old_file in out_path.glob("frame_*_*s.png"):
        try:
            old_file.unlink()
        except OSError as exc:
            raise OSError(f"无法清理旧关键帧 {old_file}: {exc}") from exc

    native_fps = _probe_video_fps(video_path)
    summary = ExtractionSummary(native_fps=round(native_fps, 3))
    sharpness_samples: List[float] = []
    last_saved: Optional[KeyframeItem] = None
    last_saved_roi: Optional[np.ndarray] = None
    best_candidate: Optional[KeyframeItem] = None
    best_dy = 0
    last_valid_frame: Optional[KeyframeItem] = None
    previous_sample_roi: Optional[np.ndarray] = None
    previous_sample_ts: Optional[float] = None
    motion_start_sec: Optional[float] = None
    pending_blur_frames = 0
    commit_seq = 0
    last_committed_ts = -1.0

    def log(event: str, **fields: object) -> None:
        if debug:
            logger.debug("[video_ffmpeg] {} {}", event, " ".join(f"{k}={v}" for k, v in fields.items()))

    def classify_blur(sharp: float) -> bool:
        if len(sharpness_samples) < 5:
            return False
        baseline = statistics.median(sharpness_samples[-30:])
        return sharp < baseline * blur_ratio_threshold

    def gray_of(item: KeyframeItem) -> np.ndarray:
        return cv2.cvtColor(extract_roi(item.image), cv2.COLOR_BGR2GRAY)

    def save_item(item: KeyframeItem, roi_gray: Optional[np.ndarray] = None) -> bool:
        nonlocal commit_seq, last_committed_ts
        # 同一帧或更早帧不重复写入，确保真实提交序列单调。
        if item.timestamp_sec <= last_committed_ts + 1e-6:
            return False
        commit_seq += 1
        ts_ms = max(0, int(round(item.timestamp_sec * 1000)))
        source = "backfill" if item.from_backfill else "sample"
        path = out_path / f"frame_{item.idx}_{item.timestamp_sec:.3f}s.png"
        if not cv2.imwrite(str(path), item.image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise IOError(f"关键帧 PNG 写入失败: {path}")
        record = {
            "commit_seq": commit_seq,
            "frame_idx": item.idx,
            "timestamp_ms": ts_ms,
            "timestamp_sec": round(item.timestamp_sec, 6),
            "source": source,
            "path": str(path),
            "sharpness": round(item.sharpness, 2),
            "low_sharpness": item.low_sharpness,
            "from_backfill": item.from_backfill,
        }
        summary.records.append(record)
        summary.saved_paths.append(path)
        summary.saved_keyframes += 1
        if item.from_backfill:
            summary.backfilled_frames += 1
        if item.low_sharpness:
            summary.low_sharpness_fallbacks += 1
        last_committed_ts = item.timestamp_sec
        log("saved", time=f"{item.timestamp_sec:.3f}", source=source,
            sharpness=f"{item.sharpness:.1f}", blurry=item.low_sharpness)
        return True

    def commit(item: KeyframeItem, roi_gray: Optional[np.ndarray] = None) -> None:
        nonlocal last_saved, last_saved_roi, best_candidate
        if save_item(item, roi_gray):
            last_saved = item
            last_saved_roi = roi_gray if roi_gray is not None else gray_of(item)
        best_candidate = None

    def choose_better(
        current: Optional[KeyframeItem], candidate: KeyframeItem
    ) -> KeyframeItem:
        if current is None:
            return candidate
        if current.low_sharpness and not candidate.low_sharpness:
            return candidate
        if current.low_sharpness == candidate.low_sharpness and candidate.sharpness > current.sharpness:
            return candidate
        return current

    def passed_candidate(old_dy: int, dy: int, height: int) -> bool:
        """已到达的位移明显回退，或越过锚点反向滚动。"""
        return old_dy * dy <= 0 or abs(old_dy) - abs(dy) > max(2, height * 0.01)

    def backfill(start_sec: float, end_sec: float) -> None:
        """
        对长区间分块补采。每块长度受 max_backfill_span_sec 限制，
        每提交一个新锚点便继续向后扫描，避免长时间滚动被整体放弃。
        """
        nonlocal last_saved, last_saved_roi
        if not enable_backfill or last_saved is None or last_saved_roi is None:
            return
        cursor = max(start_sec, last_saved.timestamp_sec)
        if end_sec <= cursor + 0.02:
            return

        while cursor < end_sec - 0.01:
            chunk_end = min(end_sec, cursor + max_backfill_span_sec)
            candidate: Optional[KeyframeItem] = None
            candidate_dy = 0
            for bf_idx, bf_ts, bf_img in iter_ffmpeg_interval_native_frames(
                video_path, cursor, chunk_end, native_fps
            ):
                if bf_ts <= last_saved.timestamp_sec + 0.002 or not cursor <= bf_ts < chunk_end:
                    continue
                roi = cv2.cvtColor(extract_roi(bf_img), cv2.COLOR_BGR2GRAY)
                sharp = compute_sharpness(roi)
                blurry = classify_blur(sharp)
                dy, _ = estimate_vertical_shift(last_saved_roi, roi)
                item = KeyframeItem(bf_idx, bf_ts, bf_img, sharp, blurry, True)
                height = roi.shape[0]
                # 先提交窗口内的候选，再用新锚点重算当前帧，避免越界帧抢占候选。
                if candidate is not None and (
                    dy is None or abs(dy) / height > max_shift_ratio
                    or passed_candidate(candidate_dy, dy, height)
                ):
                    commit(candidate)
                    candidate = None
                    dy, _ = estimate_vertical_shift(last_saved_roi, roi)
                if dy is None or not min_shift_ratio <= abs(dy) / height <= max_shift_ratio:
                    continue
                if blurry and not allow_blur_backfill_fallback:
                    continue
                candidate = choose_better(candidate, item)
                if candidate is item:
                    candidate_dy = dy

            # 块结束时最多提交一个最佳候选；随后以新锚点继续下一块。
            if candidate is not None:
                commit(candidate)

            if chunk_end <= cursor:
                break
            cursor = chunk_end
        log("backfill_done", start=f"{start_sec:.3f}", end=f"{end_sec:.3f}")

    log("started", video=video_path, output=str(out_path), native_fps=native_fps,
        sample_fps=sample_fps, backfill=enable_backfill)

    for idx, ts_sec, frame in iter_ffmpeg_lossless_frames(video_path, sample_fps):
        summary.processed_frames += 1
        roi = cv2.cvtColor(extract_roi(frame), cv2.COLOR_BGR2GRAY)
        sharp = compute_sharpness(roi)
        blurry = classify_blur(sharp)
        if not blurry:
            sharpness_samples.append(sharp)
        item = KeyframeItem(idx, ts_sec, frame, sharp, blurry, False)

        if last_saved is None:
            commit(item, roi)
            last_valid_frame = item
            previous_sample_roi, previous_sample_ts = roi, ts_sec
            continue

        # 用相邻采样帧识别滚动开始，避免静止数秒后补采跨度被静止时间撑大。
        adjacent_dy, adjacent_conf = estimate_vertical_shift(previous_sample_roi, roi)
        if adjacent_dy is not None and abs(adjacent_dy) >= roi.shape[0] * 0.08:
            if motion_start_sec is None:
                motion_start_sec = previous_sample_ts if previous_sample_ts is not None else ts_sec
        elif adjacent_dy is not None and abs(adjacent_dy) < roi.shape[0] * 0.04:
            motion_start_sec = None

        height = roi.shape[0]
        if last_saved.timestamp_sec == previous_sample_ts:
            dy, confidence = adjacent_dy, adjacent_conf
        else:
            dy, confidence = estimate_vertical_shift(last_saved_roi, roi)
        # 回滚前的清晰转折帧可能还未到保存阈值，避免折返后这部分内容消失。
        if dy is not None:
            previous_dy = dy - adjacent_dy if adjacent_dy is not None else 0
            if (last_valid_frame is not None and last_valid_frame.timestamp_sec == previous_sample_ts
                    and previous_sample_ts > last_saved.timestamp_sec
                    and 0.04 <= abs(previous_dy) / height <= max_shift_ratio
                    and passed_candidate(previous_dy, dy, height)):
                commit(last_valid_frame, previous_sample_roi)
                dy, confidence = adjacent_dy, adjacent_conf
                motion_start_sec = previous_sample_ts
            elif best_candidate is not None and (
                abs(dy) / height < min_shift_ratio or passed_candidate(best_dy, dy, height)
            ):
                commit(best_candidate)
                dy, confidence = estimate_vertical_shift(last_saved_roi, roi)
                motion_start_sec = last_saved.timestamp_sec
        log("sample", idx=idx, time=f"{ts_sec:.3f}", dy=dy,
            confidence=f"{confidence:.3f}", sharp=f"{sharp:.1f}", blurry=blurry)

        if dy is not None and abs(dy) / height < min_shift_ratio:
            pending_blur_frames = 0

        elif dy is not None and abs(dy) / height <= max_shift_ratio:
            best_candidate = choose_better(best_candidate, item)
            if best_candidate is item:
                best_dy = dy
            commit_threshold = roi.shape[0] * (max_shift_ratio * 0.9)
            if abs(dy) >= commit_threshold:
                if best_candidate.low_sharpness and pending_blur_frames < max_blur_wait_frames:
                    pending_blur_frames += 1
                else:
                    commit(best_candidate)
                    pending_blur_frames = 0
                    motion_start_sec = None

        else:
            # 先推进已有的较新清晰候选，随后从滚动起点而非上次保存时间补采。
            if best_candidate is not None and best_candidate.timestamp_sec > last_saved.timestamp_sec:
                if not best_candidate.low_sharpness or pending_blur_frames >= max_blur_wait_frames:
                    commit(best_candidate)
            elif (last_valid_frame is not None
                  and last_valid_frame.timestamp_sec > last_saved.timestamp_sec
                  and not last_valid_frame.low_sharpness):
                commit(last_valid_frame)

            recovery_start = motion_start_sec
            if recovery_start is None:
                recovery_start = max(last_saved.timestamp_sec, ts_sec - max_backfill_span_sec)
            recovery_start = max(last_saved.timestamp_sec, recovery_start)
            retry_dy, _ = estimate_vertical_shift(last_saved_roi, roi)
            if (retry_dy is None or abs(retry_dy) / height > max_shift_ratio) and ts_sec - recovery_start > 0.02:
                backfill(recovery_start, ts_sec)
                retry_dy, _ = estimate_vertical_shift(last_saved_roi, roi)

            if retry_dy is None or abs(retry_dy) / height >= min_shift_ratio:
                if blurry and pending_blur_frames < max_blur_wait_frames:
                    pending_blur_frames += 1
                else:
                    commit(item, roi)
                    pending_blur_frames = 0
                    motion_start_sec = None
            else:
                pending_blur_frames = 0
                motion_start_sec = None

        if not blurry:
            last_valid_frame = item
        previous_sample_roi, previous_sample_ts = roi, ts_sec

    if best_candidate is not None and last_saved is not None:
        if (not best_candidate.low_sharpness or last_valid_frame is None
                or last_valid_frame.timestamp_sec <= last_saved.timestamp_sec):
            commit(best_candidate)

    # 即使最后一次滚动不足 min_shift_ratio，也保留最后清晰画面，静止尾帧除外。
    if last_valid_frame is not None and last_valid_frame.timestamp_sec > last_committed_ts:
        tail_roi = gray_of(last_valid_frame)
        tail_dy, _ = estimate_vertical_shift(last_saved_roi, tail_roi)
        if tail_dy is None or abs(tail_dy) > 2:
            commit(last_valid_frame, tail_roi)

    summary.records.sort(key=lambda r: (r["timestamp_ms"], r["commit_seq"]))
    summary.saved_paths = [Path(r["path"]) for r in summary.records]
    if sharpness_samples:
        summary.baseline_sharpness = round(statistics.median(sharpness_samples[-30:]), 2)
    log("finished", processed_frames=summary.processed_frames,
        saved_keyframes=summary.saved_keyframes,
        backfilled_frames=summary.backfilled_frames,
        low_sharpness_fallbacks=summary.low_sharpness_fallbacks,
        baseline_sharpness=summary.baseline_sharpness)
    return summary


if __name__ == "__main__":
    extract_coherent_keyframes_ffmpeg(
        video_path=r"F:\video_ocr\1a9d9ac108c782ffaaab5ba928e4039f.mp4",
        output_dir=r"F:\video_ocr\artifacts\testocr\ffmpegvideotest6",
        debug=True,
    )
