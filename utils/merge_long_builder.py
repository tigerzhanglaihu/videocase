import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

TIME_PATTERN = re.compile(r"_(\d+(?:\.\d+)?)s(?=\.[^.]+$)")
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _extract_timestamp(path: Path) -> Tuple[int, float, str]:
    match = TIME_PATTERN.search(path.name)
    if match:
        return (0, float(match.group(1)), path.name)
    return (1, 0.0, path.name)


def _load_sorted_frames(folder: Optional[str]) -> List[Tuple[str, np.ndarray]]:
    if not folder:
        return []
    dir_path = Path(folder)
    if not dir_path.exists() or not dir_path.is_dir():
        return []

    files = sorted(
        [p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS],
        key=_extract_timestamp,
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
        return None

    res = cv2.matchTemplate(search_roi, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < tm_thresh:
        return None

    match_y = tail_offset + max_loc[1]
    ov_h = canvas.shape[0] - (match_y - s_top)
    if not (int(curr_h * 0.08) <= ov_h <= int(curr_h * 0.92)):
        return None

    score = _compute_pair_score(canvas[canvas.shape[0] - ov_h :], curr_body[:ov_h])
    if score < fuse_thresh:
        return None

    curr_seam = _refine_seam_to_whitespace(curr_body, ov_h - 10, y_min=0, y_max=ov_h)
    canvas_cut = canvas.shape[0] - (ov_h - curr_seam)
    return canvas_cut, curr_seam, score, (s_top, s_bot)


def _try_match_prepend_up(
    canvas: np.ndarray,
    curr_body: np.ndarray,
    tm_thresh: float = 0.85,
    fuse_thresh: float = 0.62,
) -> Optional[Tuple[int, int, float, Tuple[int, int]]]:
    """尝试将 curr_body 向上拼接到 canvas 顶部。返回 (curr_seam, canvas_cut, score, strip_box) 或 None。"""
    curr_h, curr_w = curr_body.shape[:2]
    m = max(1, int(curr_w * 0.05))
    s_top, s_bot = _select_high_info_strip(curr_body, region="bottom")
    tpl = curr_body[s_top:s_bot, m : curr_w - m]

    search_h = min(canvas.shape[0], int(curr_h * 1.4))
    search_roi = canvas[:search_h, m : curr_w - m]
    if search_roi.shape[0] < tpl.shape[0]:
        return None

    res = cv2.matchTemplate(search_roi, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < tm_thresh:
        return None

    match_y = max_loc[1]
    seam_raw = s_top - match_y
    ov_h = curr_h - seam_raw
    if seam_raw <= 10 or not (int(curr_h * 0.08) <= ov_h <= int(curr_h * 0.92)):
        return None

    score = _compute_pair_score(canvas[:ov_h], curr_body[seam_raw:])
    if score < fuse_thresh:
        return None

    curr_seam = _refine_seam_to_whitespace(curr_body, seam_raw + 10, y_min=seam_raw, y_max=curr_h - 1)
    canvas_cut = curr_seam - seam_raw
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
) -> Dict:
    """
    输入 up_dir、down_dir、merge_dir 与 debug 参数：
    1. 比较数量，多者为主序列按单一方向拼接；
    2. 少者为次序列，对主长图做严格查重与头尾补齐；
    3. 正常输出 1 张完整合并长图（极端断帧兜底分段），debug=True 时输出拼接过程图与 summary.json。
    """
    up_frames = _load_sorted_frames(up_dir)
    down_frames = _load_sorted_frames(down_dir)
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

    top_bar, bottom_bar = _detect_fixed_bars(primary_raw)
    primary_bodies = [
        (name, img[top_bar : img.shape[0] - bottom_bar]) for name, img in primary_raw
    ]
    secondary_bodies = [
        (name, img[top_bar : img.shape[0] - bottom_bar]) for name, img in secondary_raw
    ]

    # 阶段一：主序列单向拼接
    segments: List[np.ndarray] = [primary_bodies[0][1].copy()]
    seam_logs: List[List[int]] = [[]]
    process_logs: List[Dict] = [
        {"step": 0, "role": f"primary_{primary_role}", "frame": primary_bodies[0][0], "action": "init"}
    ]
    prev_small = cv2.resize(cv2.cvtColor(primary_bodies[0][1], cv2.COLOR_BGR2GRAY), (160, 280))
    step_idx = 0

    for name, curr_body in primary_bodies[1:]:
        step_idx += 1
        curr_small = cv2.resize(cv2.cvtColor(curr_body, cv2.COLOR_BGR2GRAY), (160, 280))
        if float(np.mean(np.abs(curr_small.astype(np.float32) - prev_small.astype(np.float32)))) < 1.5:
            process_logs.append({"step": step_idx, "role": f"primary_{primary_role}", "frame": name, "action": "skipped_static"})
            continue
        prev_small = curr_small

        curr_canvas = segments[-1]
        if primary_role == "down":
            res = _try_match_append_down(curr_canvas, curr_body)
            if res is not None:
                canvas_cut, curr_seam, score, strip_box = res
                segments[-1] = np.vstack([curr_canvas[:canvas_cut], curr_body[curr_seam:]])
                seam_logs[-1].append(canvas_cut)
                action = "merged_down"
            else:
                segments.append(curr_body.copy())
                seam_logs.append([])
                curr_seam, strip_box, score, action = None, None, 0.0, "new_segment"
        else:
            res = _try_match_prepend_up(curr_canvas, curr_body)
            if res is not None:
                curr_seam, canvas_cut, score, strip_box = res
                added_h = curr_seam
                segments[-1] = np.vstack([curr_body[:curr_seam], curr_canvas[canvas_cut:]])
                seam_logs[-1] = [y - canvas_cut + added_h for y in seam_logs[-1]] + [added_h]
                action = "merged_up"
            else:
                segments.append(curr_body.copy())
                seam_logs.append([])
                curr_seam, strip_box, score, action = None, None, 0.0, "new_segment"

        process_logs.append(
            {"step": step_idx, "role": f"primary_{primary_role}", "frame": name, "action": action, "score": round(score, 4)}
        )
        if debug:
            _save_debug_step(debug_dir, step_idx, name, action, curr_body, segments[-1], strip_box, curr_seam)

    # 阶段二：次序列严格查重与补齐
    unmatched_sec: List[Tuple[str, np.ndarray]] = []
    for name, curr_body in secondary_bodies:
        step_idx += 1
        if any(_is_strict_duplicate(seg, curr_body) for seg in segments):
            process_logs.append({"step": step_idx, "role": f"secondary_{secondary_role}", "frame": name, "action": "skipped_duplicate"})
            continue

        complemented = False
        for seg_idx, seg in enumerate(segments):
            # 尝试向顶部或底部补齐
            res_up = _try_match_prepend_up(seg, curr_body)
            if res_up is not None:
                curr_seam, canvas_cut, score, strip_box = res_up
                added_h = curr_seam
                segments[seg_idx] = np.vstack([curr_body[:curr_seam], seg[canvas_cut:]])
                seam_logs[seg_idx] = [y - canvas_cut + added_h for y in seam_logs[seg_idx]] + [added_h]
                action = "sec_complement_top"
                complemented = True
            else:
                res_down = _try_match_append_down(seg, curr_body)
                if res_down is not None:
                    canvas_cut, curr_seam, score, strip_box = res_down
                    segments[seg_idx] = np.vstack([seg[:canvas_cut], curr_body[curr_seam:]])
                    seam_logs[seg_idx].append(canvas_cut)
                    action = "sec_complement_bottom"
                    complemented = True

            if complemented:
                process_logs.append(
                    {"step": step_idx, "role": f"secondary_{secondary_role}", "frame": name, "action": action, "score": round(score, 4)}
                )
                if debug:
                    _save_debug_step(debug_dir, step_idx, name, action, curr_body, segments[seg_idx], strip_box, curr_seam)
                break

        if not complemented:
            unmatched_sec.append((name, curr_body))
            process_logs.append({"step": step_idx, "role": f"secondary_{secondary_role}", "frame": name, "action": "queued_unmatched"})

    # 极端兜底：次序列中完全不重合的连续帧按两两合并成段
    if unmatched_sec:
        sec_seg = unmatched_sec[0][1].copy()
        sec_seams: List[int] = []
        for name, curr_body in unmatched_sec[1:]:
            res = _try_match_append_down(sec_seg, curr_body) if secondary_role == "down" else _try_match_prepend_up(sec_seg, curr_body)
            if res is not None and secondary_role == "down":
                canvas_cut, curr_seam, _, _ = res
                sec_seg = np.vstack([sec_seg[:canvas_cut], curr_body[curr_seam:]])
                sec_seams.append(canvas_cut)
            elif res is not None and secondary_role == "up":
                curr_seam, canvas_cut, _, _ = res
                sec_seg = np.vstack([curr_body[:curr_seam], sec_seg[canvas_cut:]])
                sec_seams = [y - canvas_cut + curr_seam for y in sec_seams] + [curr_seam]
            else:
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

    if debug:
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