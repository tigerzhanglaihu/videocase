import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger
from utils.frame_sort import frame_file_sort_key

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _debug_log(enabled: bool, event: str, **fields: object) -> None:
    if enabled:
        details = " ".join(f"{key}={value!r}" for key, value in fields.items())
        logger.debug("[merge_long] {}{}", event, f" {details}" if details else "")


def _load_sorted_frames(folder: Optional[str]) -> List[Tuple[str, np.ndarray]]:
    if not folder:
        return []
    dir_path = Path(folder)
    if not dir_path.exists() or not dir_path.is_dir():
        return []

    files = sorted(
        [p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS],
        key=frame_file_sort_key,
    )
    frames: List[Tuple[str, np.ndarray]] = []
    for p in files:
        img = cv2.imread(str(p))
        if img is not None:
            frames.append((p.name, img))
    return frames


def _detect_fixed_bars(
    frames: List[Tuple[str, np.ndarray]],
    default_top_ratio: float = 0.09,
    default_bottom_ratio: float = 0.08,
) -> Tuple[int, int]:
    """用最多 8 帧样本的逐行标准差推断顶部/底部固定栏高度。"""
    h, w = frames[0][1].shape[:2]
    idx = np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int)
    grays = np.stack(
        [cv2.cvtColor(frames[i][1], cv2.COLOR_BGR2GRAY) for i in idx], axis=0
    )
    margin = max(1, int(w * 0.05))
    row_std = np.std(grays[:, :, margin : w - margin], axis=0).mean(axis=1)

    top_limit = int(h * 0.18)
    bottom_start = int(h * 0.80)
    static_thresh = 3.5

    top_h = 0
    for y in range(top_limit):
        if row_std[y] < static_thresh:
            top_h = y + 1
        elif top_h > int(h * 0.03):
            break

    bottom_h = 0
    for y in range(h - 1, bottom_start, -1):
        if row_std[y] < static_thresh:
            bottom_h = h - y
        elif bottom_h > int(h * 0.03):
            break

    if top_h < int(h * 0.02) or top_h > top_limit:
        top_h = int(h * default_top_ratio)
    if bottom_h < int(h * 0.02) or bottom_h > int(h * 0.20):
        bottom_h = int(h * default_bottom_ratio)
    return top_h, bottom_h


def _build_foreground_mask(gray_img: np.ndarray, edge_ratio: float = 0.05) -> np.ndarray:
    """以中位灰度为背景生成前景掩码，屏蔽左右边缘滚动条/控件。"""
    _, w = gray_img.shape
    bg_val = float(np.median(gray_img))
    fg = (np.abs(gray_img.astype(np.float32) - bg_val) > 14.0).astype(np.uint8)
    m = max(1, int(w * edge_ratio))
    fg[:, :m] = 0
    fg[:, w - m :] = 0
    return fg


def _select_high_info_strip(
    body_bgr: np.ndarray,
    region: str,
    strip_ratio: float = 0.28,
) -> Tuple[int, int]:
    """
    在聊天区域上半部(region='top')或下半部(region='bottom')选取前景/梯度能量最高的条带，
    避开纯色聊天背景引起的误匹配。
    """
    h, _ = body_bgr.shape[:2]
    strip_h = max(60, min(h - 2, int(h * strip_ratio)))
    gray = cv2.cvtColor(body_bgr, cv2.COLOR_BGR2GRAY)
    fg = _build_foreground_mask(gray)
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    row_energy = fg.mean(axis=1) * 2.0 + (grad_x.mean(axis=1) / 255.0)

    if region == "top":
        start_y, end_y = 0, max(strip_h + 1, int(h * 0.55))
    else:
        start_y, end_y = min(h - strip_h, int(h * 0.45)), h

    best_y, best_score = start_y, -1.0
    for y in range(start_y, end_y - strip_h + 1, 8):
        score = float(row_energy[y : y + strip_h].mean())
        if score > best_score:
            best_score = score
            best_y = y

    return best_y, best_y + strip_h


def _compute_pair_score(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    """综合前景 IoU + 像素相似 + 行投影相关，二次校验重叠置信度。"""
    gray_a = cv2.cvtColor(patch_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(patch_b, cv2.COLOR_BGR2GRAY)
    _, w = gray_a.shape
    m = max(1, int(w * 0.05))

    fg_a = _build_foreground_mask(gray_a)[:, m : w - m]
    fg_b = _build_foreground_mask(gray_b)[:, m : w - m]

    inter = np.logical_and(fg_a > 0, fg_b > 0).sum()
    union = np.logical_or(fg_a > 0, fg_b > 0).sum()
    fg_iou = float(inter / union) if union > 0 else 1.0

    diff = np.abs(
        gray_a[:, m : w - m].astype(np.float32) - gray_b[:, m : w - m].astype(np.float32)
    )
    pixel_sim = float(max(0.0, 1.0 - diff.mean() / 255.0))

    proj_a, proj_b = fg_a.mean(axis=1), fg_b.mean(axis=1)
    if np.std(proj_a) > 1e-5 and np.std(proj_b) > 1e-5:
        row_corr = max(0.0, float(np.corrcoef(proj_a, proj_b)[0, 1]))
    else:
        row_corr = 0.0

    return 0.45 * fg_iou + 0.35 * pixel_sim + 0.20 * row_corr


def _refine_seam_to_whitespace(
    body_bgr: np.ndarray,
    seam_y: int,
    y_min: int,
    y_max: int,
) -> int:
    """在允许区间内将接缝挪到文字少、梯度低、非背景色像素少的气泡空行。"""
    h, w = body_bgr.shape[:2]
    m = max(1, int(w * 0.05))
    y_start = max(0, max(y_min, seam_y - 22))
    y_end = min(h - 1, min(y_max, seam_y + 22))
    if y_end <= y_start:
        return max(y_min, min(y_max, seam_y))

    roi = body_bgr[y_start : y_end + 1, m : w - m]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bg_bgr = np.median(roi.reshape(-1, 3), axis=0)
    color_diff = np.linalg.norm(roi.astype(np.float32) - bg_bgr, axis=2)
    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )

    row_cost = (color_diff > 12.0).mean(axis=1) * 2.0 + grad.mean(axis=1) / 255.0
    offsets = np.abs(np.arange(y_start, y_end + 1) - seam_y) * 0.005
    best_idx = int(np.argmin(row_cost + offsets))
    return y_start + best_idx


def _try_match_append_down(
    canvas: np.ndarray,
    curr_body: np.ndarray,
    tm_thresh: float = 0.85,
    fuse_thresh: float = 0.62,
    *,
    debug: bool = False,
    context: str = "",
) -> Optional[Tuple[int, int, float, Tuple[int, int]]]:
    """尝试将 curr_body 向下拼接到 canvas 底部。返回 (canvas_cut, curr_seam, score, strip_box) 或 None。"""
    curr_h, curr_w = curr_body.shape[:2]
    m = max(1, int(curr_w * 0.05))
    s_top, s_bot = _select_high_info_strip(curr_body, region="top")
    tpl = curr_body[s_top:s_bot, m : curr_w - m]

    search_h = min(canvas.shape[0], int(curr_h * 1.4))
    tail_offset = canvas.shape[0] - search_h
    search_roi = canvas[tail_offset:, m : curr_w - m]
    if search_roi.shape[0] < tpl.shape[0]:
        _debug_log(debug, "match_rejected", direction="down", context=context,
                   reason="search_roi_too_short", roi_height=search_roi.shape[0],
                   template_height=tpl.shape[0])
        return None

    res = cv2.matchTemplate(search_roi, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < tm_thresh:
        _debug_log(debug, "match_rejected", direction="down", context=context,
                   reason="template_score_below_threshold", template_score=round(float(max_val), 4),
                   threshold=tm_thresh, strip=(s_top, s_bot))
        return None

    match_y = tail_offset + max_loc[1]
    ov_h = canvas.shape[0] - (match_y - s_top)
    if not (int(curr_h * 0.08) <= ov_h <= int(curr_h * 0.92)):
        _debug_log(debug, "match_rejected", direction="down", context=context,
                   reason="overlap_height_out_of_range", overlap_height=ov_h,
                   allowed=(int(curr_h * 0.08), int(curr_h * 0.92)), match_y=match_y)
        return None

    score = _compute_pair_score(canvas[canvas.shape[0] - ov_h :], curr_body[:ov_h])
    if score < fuse_thresh:
        _debug_log(debug, "match_rejected", direction="down", context=context,
                   reason="fuse_score_below_threshold", template_score=round(float(max_val), 4),
                   fuse_score=round(score, 4), threshold=fuse_thresh, overlap_height=ov_h)
        return None

    curr_seam = _refine_seam_to_whitespace(curr_body, ov_h - 10, y_min=0, y_max=ov_h)
    canvas_cut = canvas.shape[0] - (ov_h - curr_seam)
    _debug_log(debug, "match_accepted", direction="down", context=context,
               template_score=round(float(max_val), 4), fuse_score=round(score, 4),
               overlap_height=ov_h, strip=(s_top, s_bot), seam=curr_seam,
               canvas_cut=canvas_cut)
    return canvas_cut, curr_seam, score, (s_top, s_bot)


def _try_match_prepend_up(
    canvas: np.ndarray,
    curr_body: np.ndarray,
    tm_thresh: float = 0.85,
    fuse_thresh: float = 0.62,
    *,
    debug: bool = False,
    context: str = "",
) -> Optional[Tuple[int, int, float, Tuple[int, int]]]:
    """尝试将 curr_body 向上拼接到 canvas 顶部。返回 (curr_seam, canvas_cut, score, strip_box) 或 None。"""
    curr_h, curr_w = curr_body.shape[:2]
    m = max(1, int(curr_w * 0.05))
    s_top, s_bot = _select_high_info_strip(curr_body, region="bottom")
    tpl = curr_body[s_top:s_bot, m : curr_w - m]

    search_h = min(canvas.shape[0], int(curr_h * 1.4))
    search_roi = canvas[:search_h, m : curr_w - m]
    if search_roi.shape[0] < tpl.shape[0]:
        _debug_log(debug, "match_rejected", direction="up", context=context,
                   reason="search_roi_too_short", roi_height=search_roi.shape[0],
                   template_height=tpl.shape[0])
        return None

    res = cv2.matchTemplate(search_roi, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < tm_thresh:
        _debug_log(debug, "match_rejected", direction="up", context=context,
                   reason="template_score_below_threshold", template_score=round(float(max_val), 4),
                   threshold=tm_thresh, strip=(s_top, s_bot))
        return None

    match_y = max_loc[1]
    seam_raw = s_top - match_y
    ov_h = curr_h - seam_raw
    if seam_raw <= 10 or not (int(curr_h * 0.08) <= ov_h <= int(curr_h * 0.92)):
        _debug_log(debug, "match_rejected", direction="up", context=context,
                   reason="overlap_height_out_of_range", overlap_height=ov_h,
                   allowed=(int(curr_h * 0.08), int(curr_h * 0.92)), seam_raw=seam_raw,
                   match_y=match_y)
        return None

    score = _compute_pair_score(canvas[:ov_h], curr_body[seam_raw:])
    if score < fuse_thresh:
        _debug_log(debug, "match_rejected", direction="up", context=context,
                   reason="fuse_score_below_threshold", template_score=round(float(max_val), 4),
                   fuse_score=round(score, 4), threshold=fuse_thresh, overlap_height=ov_h)
        return None

    curr_seam = _refine_seam_to_whitespace(curr_body, seam_raw + 10, y_min=seam_raw, y_max=curr_h - 1)
    canvas_cut = curr_seam - seam_raw
    _debug_log(debug, "match_accepted", direction="up", context=context,
               template_score=round(float(max_val), 4), fuse_score=round(score, 4),
               overlap_height=ov_h, strip=(s_top, s_bot), seam=curr_seam,
               canvas_cut=canvas_cut)
    return curr_seam, canvas_cut, score, (s_top, s_bot)


def _is_strict_duplicate(canvas: np.ndarray, curr_body: np.ndarray) -> bool:
    """
    严格查重：只有整块聊天气泡区域内容在 canvas 中几乎完全一致（分块校验均通过）才返回 True；
    只要局部出现不同气泡或时间提示，即视为不重复。
    """
    curr_h, curr_w = curr_body.shape[:2]
    if canvas.shape[0] < curr_h:
        return False

    m = max(1, int(curr_w * 0.05))
    s_top, s_bot = _select_high_info_strip(curr_body, region="top")
    tpl = curr_body[s_top:s_bot, m : curr_w - m]

    res = cv2.matchTemplate(canvas[:, m : curr_w - m], tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.85:
        return False

    cand_top = max_loc[1] - s_top
    if cand_top < 0 or cand_top + curr_h > canvas.shape[0]:
        return False

    patch_canvas = cv2.cvtColor(canvas[cand_top : cand_top + curr_h, m : curr_w - m], cv2.COLOR_BGR2GRAY)
    patch_curr = cv2.cvtColor(curr_body[:, m : curr_w - m], cv2.COLOR_BGR2GRAY)
    abs_diff = np.abs(patch_canvas.astype(np.float32) - patch_curr.astype(np.float32))

    # 分条带严格检查（每 40px 一块），防止大面积纯色背景稀释局部气泡差异
    block_h = 40
    for y in range(0, curr_h, block_h):
        block = abs_diff[y : min(curr_h, y + block_h)]
        if float(block.mean()) > 5.0 or float((block > 18.0).mean()) > 0.015:
            return False
    return True


def _merge_segments_via_bridge(
    bridge_image: np.ndarray,
    matches: list[tuple[int, str, tuple[int, int, float, Tuple[int, int]]]],
    segments: List[np.ndarray],
    seam_logs: List[List[int]],
    *,
    debug: bool,
    context: str,
) -> tuple[np.ndarray, List[int]] | None:
    """Compose matched segments in the bridge frame's vertical coordinate space."""
    placements: list[tuple[int, np.ndarray, List[int], str]] = [(0, bridge_image, [], "bridge")]
    for segment_idx, _direction, result in matches:
        # Match helpers return frame and canvas seam positions. Their difference
        # is the frame's top offset relative to the matched segment.
        frame_offset = result[1] - result[0]
        placements.append((
            -frame_offset,
            segments[segment_idx],
            seam_logs[segment_idx],
            f"segment_{segment_idx + 1}",
        ))
    placements.sort(key=lambda item: item[0])

    canvas_origin, canvas, canvas_seams, canvas_name = placements[0]
    canvas_seams = list(canvas_seams)
    for origin, image, image_seams, image_name in placements[1:]:
        offset = origin - canvas_origin
        overlap_height = min(canvas.shape[0] - offset, image.shape[0])
        if offset < 0 or overlap_height <= 0:
            _debug_log(debug, "bridge_composition_rejected", context=context,
                       reason="components_do_not_overlap", canvas=canvas_name,
                       incoming=image_name, offset=offset, overlap_height=overlap_height)
            return None

        overlap_score = _compute_pair_score(
            canvas[offset : offset + overlap_height], image[:overlap_height]
        )
        if overlap_score < 0.62:
            _debug_log(debug, "bridge_composition_rejected", context=context,
                       reason="overlap_score_below_threshold", canvas=canvas_name,
                       incoming=image_name, overlap_score=round(overlap_score, 4),
                       threshold=0.62, overlap_height=overlap_height)
            return None

        seam = _refine_seam_to_whitespace(
            image, overlap_height - 10, y_min=0, y_max=overlap_height
        )
        canvas_cut = canvas.shape[0] - (overlap_height - seam)
        canvas = np.vstack([canvas[:canvas_cut], image[seam:]])
        canvas_seams = (
            [y for y in canvas_seams if y < canvas_cut]
            + [canvas_cut]
            + [canvas_cut + y - seam for y in image_seams if y >= seam]
        )
        _debug_log(debug, "bridge_component_composed", context=context,
                   incoming=image_name, overlap_height=overlap_height,
                   overlap_score=round(overlap_score, 4), seam=seam,
                   canvas_cut=canvas_cut, resulting_size=canvas.shape[:2])
        canvas_name = f"{canvas_name}+{image_name}"

    return canvas, canvas_seams


def _save_debug_step(
    debug_dir: Path,
    step_idx: int,
    frame_name: str,
    action: str,
    curr_body: np.ndarray,
    canvas_snapshot: np.ndarray,
    strip_box: Optional[Tuple[int, int]] = None,
    curr_seam: Optional[int] = None,
) -> None:
    """保存单步拼接过程对比图：左侧为当前帧标注图，右侧为当前长图局部/全览。"""
    left = curr_body.copy()
    if strip_box:
        cv2.rectangle(left, (5, strip_box[0]), (left.shape[1] - 5, strip_box[1]), (255, 180, 0), 2)
    if curr_seam is not None:
        cv2.line(left, (0, curr_seam), (left.shape[1], curr_seam), (0, 255, 0), 3)

    target_h = left.shape[0]
    snap_h = min(canvas_snapshot.shape[0], target_h * 2)
    if "up" in action or "top" in action:
        right_roi = canvas_snapshot[:snap_h]
    else:
        right_roi = canvas_snapshot[canvas_snapshot.shape[0] - snap_h :]

    scale = target_h / right_roi.shape[0]
    right = cv2.resize(right_roi, (max(1, int(right_roi.shape[1] * scale)), target_h))

    vis = np.hstack([left, np.full((target_h, 12, 3), 220, dtype=np.uint8), right])
    cv2.putText(vis, f"Step {step_idx}: {action}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    safe_name = Path(frame_name).stem
    cv2.imwrite(str(debug_dir / f"step_{step_idx:03d}_{action}_{safe_name}.jpg"), vis)


def merge_up_down_chat_images(
    up_dir: Optional[str],
    down_dir: Optional[str],
    merge_dir: str,
    debug: bool = False,
    *,
    content_only: bool = False,
) -> Dict:
    """
    输入 up_dir、down_dir、merge_dir 与 debug 参数：
    1. 比较数量，多者为主序列按单一方向拼接；
    2. 少者为次序列，对主长图做严格查重与头尾补齐；
    3. 正常输出 1 张完整合并长图（极端断帧兜底分段），debug=True 时输出拼接过程图与 summary.json。
    """
    up_frames = _load_sorted_frames(up_dir)
    down_frames = _load_sorted_frames(down_dir)
    _debug_log(debug, "merge_started", up_dir=up_dir, down_dir=down_dir,
               merge_dir=merge_dir, up_frames=len(up_frames), down_frames=len(down_frames))
    if not up_frames and not down_frames:
        raise FileNotFoundError("up_dir 与 down_dir 中均未找到有效图片")

    out_path = Path(merge_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    debug_dir = out_path / "debug_process"
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    # 判定主辅序列
    if len(down_frames) >= len(up_frames):
        primary_role, primary_raw = "down", down_frames
        secondary_role, secondary_raw = "up", up_frames
    else:
        primary_role, primary_raw = "up", up_frames
        secondary_role, secondary_raw = "down", down_frames

    _debug_log(debug, "sequence_roles_selected", primary=primary_role,
               primary_frames=len(primary_raw), secondary=secondary_role,
               secondary_frames=len(secondary_raw))

    # 已裁正文直接参与拼接，避免二次扣除上下栏。
    top_bar, bottom_bar = (0, 0) if content_only else _detect_fixed_bars(primary_raw)
    _debug_log(debug, "fixed_bars_detected", top=top_bar, bottom=bottom_bar,
               source_size=primary_raw[0][1].shape[:2])
    primary_bodies = [
        (name, img[top_bar : img.shape[0] - bottom_bar]) for name, img in primary_raw
    ]
    secondary_bodies = [
        (name, img[top_bar : img.shape[0] - bottom_bar]) for name, img in secondary_raw
    ]

    # 阶段一：主序列单向拼接
    segments: List[np.ndarray] = [primary_bodies[0][1].copy()]
    _debug_log(debug, "initial_segment_created", step=0, role=primary_role,
               frame=primary_bodies[0][0], size=segments[0].shape[:2])
    seam_logs: List[List[int]] = [[]]
    process_logs: List[Dict] = [
        {"step": 0, "role": f"primary_{primary_role}", "frame": primary_bodies[0][0], "action": "init"}
    ]
    prev_small = cv2.resize(cv2.cvtColor(primary_bodies[0][1], cv2.COLOR_BGR2GRAY), (160, 280))
    step_idx = 0

    for name, curr_body in primary_bodies[1:]:
        step_idx += 1
        curr_small = cv2.resize(cv2.cvtColor(curr_body, cv2.COLOR_BGR2GRAY), (160, 280))
        static_difference = float(np.mean(np.abs(curr_small.astype(np.float32) - prev_small.astype(np.float32))))
        if static_difference < 1.5:
            process_logs.append({"step": step_idx, "role": f"primary_{primary_role}", "frame": name, "action": "skipped_static"})
            _debug_log(debug, "primary_frame_skipped", step=step_idx, frame=name,
                       reason="static_frame", difference=round(static_difference, 4), threshold=1.5)
            continue
        prev_small = curr_small

        matched_segment: int | None = None
        matched_result = None
        for candidate_idx, curr_canvas in enumerate(segments):
            segment_number = candidate_idx + 1
            context = f"primary step={step_idx} frame={name} segment={segment_number}"
            directions = ("down", "up") if primary_role == "down" else ("up", "down")
            for direction in directions:
                _debug_log(debug, "primary_match_attempt", step=step_idx, frame=name,
                           preferred_direction=primary_role, direction=direction,
                           segment=segment_number, canvas_size=curr_canvas.shape[:2],
                           frame_size=curr_body.shape[:2])
                candidate_result = (
                    _try_match_append_down(curr_canvas, curr_body, debug=debug, context=context)
                    if direction == "down"
                    else _try_match_prepend_up(curr_canvas, curr_body, debug=debug, context=context)
                )
                if candidate_result is not None:
                    matched_segment = candidate_idx
                    matched_result = candidate_result
                    matched_direction = direction
                    break
            if matched_segment is not None:
                break

        if matched_segment is None:
            segments.append(curr_body.copy())
            seam_logs.append([])
            curr_seam, strip_box, score = None, None, 0.0
            action = "new_segment"
            target_segment = len(segments) - 1
            _debug_log(debug, "primary_residual_segment_created", step=step_idx,
                       frame=name, segment=target_segment + 1,
                       reason="no_existing_primary_segment_matched",
                       size=curr_body.shape[:2])
        else:
            target_segment = matched_segment
            curr_canvas = segments[target_segment]
            if matched_direction == "down":
                canvas_cut, curr_seam, score, strip_box = matched_result
                segments[target_segment] = np.vstack(
                    [curr_canvas[:canvas_cut], curr_body[curr_seam:]]
                )
                seam_logs[target_segment].append(canvas_cut)
                action = "merged_down"
            else:
                curr_seam, canvas_cut, score, strip_box = matched_result
                added_h = curr_seam
                segments[target_segment] = np.vstack(
                    [curr_body[:curr_seam], curr_canvas[canvas_cut:]]
                )
                seam_logs[target_segment] = [
                    y - canvas_cut + added_h for y in seam_logs[target_segment]
                ] + [added_h]
                action = "merged_up"

        process_logs.append(
            {"step": step_idx, "role": f"primary_{primary_role}", "frame": name, "action": action, "score": round(score, 4)}
        )
        _debug_log(debug, "primary_frame_result", step=step_idx, frame=name,
                   action=action, fuse_score=round(score, 4),
                   segment=target_segment + 1, segment_count=len(segments),
                   current_segment_size=segments[target_segment].shape[:2],
                   seam=curr_seam, strip=strip_box)
        if debug:
            _save_debug_step(debug_dir, step_idx, name, action, curr_body,
                             segments[target_segment], strip_box, curr_seam)

    # 阶段二：次序列严格查重与补齐
    unmatched_sec: List[Tuple[str, np.ndarray]] = []
    for name, curr_body in secondary_bodies:
        step_idx += 1
        duplicate_segment = next(
            (idx for idx, seg in enumerate(segments, start=1)
             if _is_strict_duplicate(seg, curr_body)),
            None,
        )
        if duplicate_segment is not None:
            process_logs.append({"step": step_idx, "role": f"secondary_{secondary_role}", "frame": name, "action": "skipped_duplicate"})
            _debug_log(debug, "secondary_frame_skipped", step=step_idx, frame=name,
                       reason="strict_duplicate", matched_segment=duplicate_segment)
            continue
        _debug_log(debug, "secondary_duplicate_check", step=step_idx, frame=name,
                   result="not_duplicate", compared_segments=len(segments))

        candidate_matches: list[tuple[float, int, str, tuple[int, int, float, Tuple[int, int]]]] = []
        for seg_idx, seg in enumerate(segments):
            context = f"secondary step={step_idx} frame={name} segment={seg_idx + 1}"
            _debug_log(debug, "secondary_match_attempt", step=step_idx, frame=name,
                       segment=seg_idx + 1, canvas_size=seg.shape[:2],
                       frame_size=curr_body.shape[:2], direction="up")
            res_up = _try_match_prepend_up(seg, curr_body, debug=debug, context=context)
            if res_up is not None:
                candidate_matches.append((res_up[2], seg_idx, "up", res_up))

            _debug_log(debug, "secondary_match_attempt", step=step_idx, frame=name,
                       segment=seg_idx + 1, canvas_size=seg.shape[:2],
                       frame_size=curr_body.shape[:2], direction="down")
            res_down = _try_match_append_down(seg, curr_body, debug=debug, context=context)
            if res_down is not None:
                candidate_matches.append((res_down[2], seg_idx, "down", res_down))

        if candidate_matches:
            best_by_segment: dict[int, tuple[float, int, str, tuple[int, int, float, Tuple[int, int]]]] = {}
            for match in candidate_matches:
                previous = best_by_segment.get(match[1])
                if previous is None or match[0] > previous[0]:
                    best_by_segment[match[1]] = match

            distinct_matches = list(best_by_segment.values())
            bridge_count = 0
            target_idx = -1
            score = 0.0
            action = ""
            if len(distinct_matches) >= 2:
                bridge_context = f"secondary frame={name} matched_segments={sorted(best_by_segment)}"
                composed = _merge_segments_via_bridge(
                    curr_body,
                    [(segment_idx, direction, result)
                     for _, segment_idx, direction, result in distinct_matches],
                    segments,
                    seam_logs,
                    debug=debug,
                    context=bridge_context,
                )
                if composed is not None:
                    segments_to_merge = sorted(best_by_segment)
                    target_idx = segments_to_merge[0]
                    segments[target_idx], seam_logs[target_idx] = composed
                    for remove_idx in reversed(segments_to_merge[1:]):
                        del segments[remove_idx]
                        del seam_logs[remove_idx]
                    bridge_count = len(segments_to_merge) - 1
                    score = max(match[0] for match in distinct_matches)
                    action = "sec_bridge_segments"
                    _debug_log(debug, "secondary_frame_bridged_segments", step=step_idx,
                               frame=name, merged_segments=segments_to_merge,
                               retained_segment=target_idx + 1,
                               fuse_scores=[round(match[0], 4) for match in distinct_matches],
                               resulting_size=segments[target_idx].shape[:2])
                else:
                    _debug_log(debug, "secondary_bridge_fallback", step=step_idx,
                               frame=name, reason="composed_overlap_validation_failed",
                               matched_segments=sorted(best_by_segment))

            if bridge_count == 0:
                score, target_idx, direction, result = max(
                    candidate_matches, key=lambda item: item[0]
                )
                if direction == "up":
                    curr_seam, canvas_cut, _, strip_box = result
                    added_h = curr_seam
                    segments[target_idx] = np.vstack(
                        [curr_body[:curr_seam], segments[target_idx][canvas_cut:]]
                    )
                    seam_logs[target_idx] = [
                        y - canvas_cut + added_h for y in seam_logs[target_idx]
                    ] + [added_h]
                    action = "sec_complement_top"
                else:
                    canvas_cut, curr_seam, _, strip_box = result
                    segments[target_idx] = np.vstack(
                        [segments[target_idx][:canvas_cut], curr_body[curr_seam:]]
                    )
                    seam_logs[target_idx].append(canvas_cut)
                    action = "sec_complement_bottom"

                _debug_log(debug, "secondary_frame_attached", step=step_idx, frame=name,
                           segment=target_idx + 1, direction=direction,
                           fuse_score=round(score, 4), candidates=len(candidate_matches),
                           resulting_size=segments[target_idx].shape[:2])
                if debug:
                    _save_debug_step(debug_dir, step_idx, name, action, curr_body,
                                     segments[target_idx], strip_box, curr_seam)

            # A supplement can extend one component enough to bridge another.
            other_idx = 0
            while other_idx < len(segments):
                if other_idx == target_idx:
                    other_idx += 1
                    continue
                target_canvas = segments[target_idx]
                other_canvas = segments[other_idx]
                context = (
                    f"secondary_bridge step={step_idx} frame={name} "
                    f"segments={target_idx + 1},{other_idx + 1}"
                )
                bridge_matches: list[tuple[float, str, tuple[int, int, float, Tuple[int, int]]]] = []
                res_up = _try_match_prepend_up(
                    target_canvas, other_canvas, debug=debug, context=context
                )
                if res_up is not None:
                    bridge_matches.append((res_up[2], "up", res_up))
                res_down = _try_match_append_down(
                    target_canvas, other_canvas, debug=debug, context=context
                )
                if res_down is not None:
                    bridge_matches.append((res_down[2], "down", res_down))

                if not bridge_matches:
                    other_idx += 1
                    continue

                bridge_score, bridge_direction, bridge_result = max(
                    bridge_matches, key=lambda item: item[0]
                )
                target_seams = seam_logs[target_idx]
                other_seams = seam_logs[other_idx]
                if bridge_direction == "up":
                    other_seam, target_cut, _, _ = bridge_result
                    segments[target_idx] = np.vstack(
                        [other_canvas[:other_seam], target_canvas[target_cut:]]
                    )
                    seam_logs[target_idx] = (
                        [y for y in other_seams if y < other_seam]
                        + [other_seam]
                        + [y - target_cut + other_seam for y in target_seams if y >= target_cut]
                    )
                else:
                    target_cut, other_seam, _, _ = bridge_result
                    segments[target_idx] = np.vstack(
                        [target_canvas[:target_cut], other_canvas[other_seam:]]
                    )
                    seam_logs[target_idx] = (
                        [y for y in target_seams if y < target_cut]
                        + [target_cut]
                        + [target_cut + y - other_seam for y in other_seams if y >= other_seam]
                    )

                _debug_log(debug, "secondary_segments_bridged", step=step_idx,
                           frame=name, direction=bridge_direction,
                           retained_segment=target_idx + 1, removed_segment=other_idx + 1,
                           fuse_score=round(bridge_score, 4),
                           resulting_size=segments[target_idx].shape[:2])
                if debug:
                    _save_debug_step(debug_dir, step_idx, name,
                                     f"secondary_bridge_{bridge_direction}", other_canvas,
                                     segments[target_idx], bridge_result[3],
                                     bridge_result[0] if bridge_direction == "up" else bridge_result[1])
                del segments[other_idx]
                del seam_logs[other_idx]
                if other_idx < target_idx:
                    target_idx -= 1
                bridge_count += 1
                other_idx = 0

            process_logs.append(
                {"step": step_idx, "role": f"secondary_{secondary_role}", "frame": name,
                 "action": action, "score": round(score, 4), "bridged_segments": bridge_count}
            )
        else:
            unmatched_sec.append((name, curr_body))
            process_logs.append({"step": step_idx, "role": f"secondary_{secondary_role}", "frame": name, "action": "queued_unmatched"})
            _debug_log(debug, "secondary_frame_unmatched", step=step_idx, frame=name,
                       reason="no_segment_match", queued=len(unmatched_sec))

    # 极端兜底：次序列中完全不重合的连续帧按两两合并成段
    if unmatched_sec:
        sec_seg = unmatched_sec[0][1].copy()
        sec_seams: List[int] = []
        for name, curr_body in unmatched_sec[1:]:
            context = f"unmatched_fallback frame={name} role={secondary_role}"
            _debug_log(debug, "fallback_match_attempt", frame=name, role=secondary_role,
                       canvas_size=sec_seg.shape[:2], frame_size=curr_body.shape[:2])
            fallback_directions = ("down", "up") if secondary_role == "down" else ("up", "down")
            res = None
            fallback_direction = None
            for direction in fallback_directions:
                _debug_log(debug, "fallback_direction_attempt", frame=name,
                           preferred_direction=secondary_role, direction=direction)
                res = (
                    _try_match_append_down(sec_seg, curr_body, debug=debug, context=context)
                    if direction == "down"
                    else _try_match_prepend_up(sec_seg, curr_body, debug=debug, context=context)
                )
                if res is not None:
                    fallback_direction = direction
                    break
            if res is not None and fallback_direction == "down":
                canvas_cut, curr_seam, _, _ = res
                sec_seg = np.vstack([sec_seg[:canvas_cut], curr_body[curr_seam:]])
                sec_seams.append(canvas_cut)
            elif res is not None and fallback_direction == "up":
                curr_seam, canvas_cut, _, _ = res
                sec_seg = np.vstack([curr_body[:curr_seam], sec_seg[canvas_cut:]])
                sec_seams = [y - canvas_cut + curr_seam for y in sec_seams] + [curr_seam]
            if res is not None:
                _debug_log(debug, "fallback_frame_merged", frame=name,
                           direction=fallback_direction, resulting_size=sec_seg.shape[:2])
            else:
                _debug_log(debug, "fallback_segment_created", frame=name,
                           previous_segment_size=sec_seg.shape[:2], new_segment_size=curr_body.shape[:2])
                process_logs.append({"step": step_idx, "role": "secondary_fallback",
                                     "frame": name, "action": "fallback_new_segment"})
                segments.append(sec_seg)
                seam_logs.append(sec_seams)
                sec_seg = curr_body.copy()
                sec_seams = []
        segments.append(sec_seg)
        seam_logs.append(sec_seams)

    # 输出最终合并长图到 merge_dir
    merged_paths: List[str] = []
    for idx, seg in enumerate(segments, start=1):
        out_file = out_path / f"merged_long_{idx:03d}.jpg"
        cv2.imwrite(str(out_file), seg)
        merged_paths.append(str(out_file))

        if debug:
            dbg_img = seg.copy()
            for y in seam_logs[idx - 1]:
                cv2.line(dbg_img, (0, y), (dbg_img.shape[1], y), (0, 255, 0), 2)
            cv2.imwrite(str(debug_dir / f"final_seam_debug_{idx:03d}.jpg"), dbg_img)
        _debug_log(debug, "output_segment_written", segment=idx, path=out_file,
                   size=seg.shape[:2], seams=len(seam_logs[idx - 1]))

    if debug:
        action_counts: Dict[str, int] = {}
        for record in process_logs:
            action = str(record["action"])
            action_counts[action] = action_counts.get(action, 0) + 1
        primary_merge_count = sum(
            1 for record in process_logs
            if str(record.get("role", "")).startswith("primary_")
            and record.get("action") in {"merged_up", "merged_down"}
        )
        secondary_supplement_count = sum(
            1 for record in process_logs
            if str(record.get("action", "")).startswith(("sec_complement_", "sec_bridge_segments"))
        )
        secondary_bridge_count = sum(
            int(record.get("bridged_segments", 0)) for record in process_logs
        )
        _debug_log(debug, "merge_completed", up_frames=len(up_frames),
                   down_frames=len(down_frames), primary_role=primary_role,
                   primary_merge_count=primary_merge_count,
                   secondary_supplement_count=secondary_supplement_count,
                   secondary_bridged_segments=secondary_bridge_count,
                   output_segments=len(segments), residual_segments=max(0, len(segments) - 1),
                   action_counts=action_counts,
                   unmatched_secondary=len(unmatched_sec), merged_images=merged_paths)
        with open(debug_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "primary_role": primary_role,
                    "up_count": len(up_frames),
                    "down_count": len(down_frames),
                    "fixed_bars": {"top": top_bar, "bottom": bottom_bar},
                    "merged_images": merged_paths,
                    "steps": process_logs,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    return {
        "merged_images": merged_paths,
        "primary_role": primary_role,
        "debug_dir": str(debug_dir) if debug else None,
    }

if __name__ == "__main__":
    merge_up_down_chat_images(
    up_dir=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\keyframes_forward",
    down_dir=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\keyframes_reverse",
    merge_dir=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\ttt",
    debug=True,
    )
