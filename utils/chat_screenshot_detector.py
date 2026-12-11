"""
手机端完整聊天截图识别器（微信 / QQ / 其他）

基于多维度视觉特征融合打分：
1. 预处理与动态 ROI 切分（支持常规底栏与软键盘弹出场景）
2. 头像轮廓几何特征（凸包修正，区分微信圆角矩形 vs QQ 正圆形）
3. 底部输入栏结构特征（局部亮度差提取输入框，区分微信单行四段式 vs QQ 多图标快捷栏）
4. 己方聊天气泡色彩特征（微信浅色/深色绿气泡 vs QQ 默认蓝气泡）
5. 顶栏图标布局与可选轻量 OCR 兜底
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DetectionDebugInfo:
    """调试信息结构体"""
    image_size: Tuple[int, int]
    keyboard_detected: bool
    top_roi: Tuple[int, int, int, int]
    body_roi: Tuple[int, int, int, int]
    bottom_roi: Tuple[int, int, int, int]
    avatar_stats: Dict[str, float] = field(default_factory=dict)
    bubble_stats: Dict[str, float] = field(default_factory=dict)
    bottom_bar_stats: Dict[str, float] = field(default_factory=dict)
    top_bar_stats: Dict[str, float] = field(default_factory=dict)
    ocr_hits: List[str] = field(default_factory=list)
    score_wechat: float = 0.0
    score_qq: float = 0.0
    predicted_type: str = "other"
    debug_image_path: Optional[str] = None


def _imread_unicode(image_path: str) -> Optional[np.ndarray]:
    """兼容包含中文路径的图片读取"""
    if not os.path.isfile(image_path):
        return None
    data = np.fromfile(image_path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite_unicode(save_path: str, img: np.ndarray) -> bool:
    """兼容包含中文路径的图片保存"""
    ext = os.path.splitext(save_path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(save_path)
    return True


def _resize_by_width(img: np.ndarray, target_width: int = 720) -> np.ndarray:
    """按目标宽度等比缩放，消除不同手机分辨率差异"""
    h, w = img.shape[:2]
    if w == target_width:
        return img.copy()
    scale = target_width / float(w)
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img, (target_width, new_h), interpolation=interp)


def _detect_keyboard_top(img: np.ndarray) -> Optional[int]:
    """
    检测屏幕下半部分是否弹出软键盘。
    软键盘区域通常具有高密度、规则水平/垂直分布的按键边缘。
    返回键盘上边界 y 坐标；若未检测到则返回 None。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    y_start = int(h * 0.52)
    y_end = int(h * 0.92)
    row_density = np.mean(edges[y_start:y_end, :] > 0, axis=1)

    bottom_tail_density = float(np.mean(row_density[int(len(row_density) * 0.45):]))
    if bottom_tail_density < 0.045:
        return None

    smooth = np.convolve(row_density, np.ones(11) / 11.0, mode="same")
    for idx in range(5, len(smooth) - 20):
        if smooth[idx] > 0.05 and np.mean(smooth[idx:idx + 20]) > 0.055:
            if np.mean(smooth[max(0, idx - 8):idx]) < smooth[idx] * 0.75:
                return y_start + idx

    return None


def _compute_rois(img: np.ndarray) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int], bool]:
    """划分顶栏、聊天主区、底栏 ROI: (x1, y1, x2, y2)"""
    h, w = img.shape[:2]
    # 收窄顶栏下界至 9.8%，避免框入聊天区第一行时间戳
    top_y1 = int(h * 0.042)
    top_y2 = int(h * 0.098)

    kb_top = _detect_keyboard_top(img)
    if kb_top is not None and kb_top > int(h * 0.48):
        bot_y2 = kb_top
        bot_y1 = max(top_y2 + 20, kb_top - int(h * 0.075))
        keyboard_detected = True
    else:
        # 收窄常规底栏上界至 90.5%，避免框入最后一条消息文字与头像底部
        bot_y1 = int(h * 0.905)
        bot_y2 = int(h * 0.972)
        keyboard_detected = False

    top_roi = (0, top_y1, w, top_y2)
    body_roi = (0, top_y2, w, bot_y1)
    bottom_roi = (0, bot_y1, w, bot_y2)
    return top_roi, body_roi, bottom_roi, keyboard_detected


def _analyze_avatars(
    img: np.ndarray,
    body_roi: Tuple[int, int, int, int],
) -> Tuple[float, float, Dict[str, float], List[Tuple[int, int, int, int, str]]]:
    """
    维度一：头像轮廓形状检测（使用凸包修正复杂内部纹理造成的周长虚高）。
    微信：圆角矩形（extent ~ 0.85-0.98, circularity ~ 0.76-0.86）
    QQ：正圆形（extent ~ 0.70-0.83, circularity ~ 0.87-0.98）
    """
    bx1, by1, bx2, by2 = body_roi
    body = img[by1:by2, bx1:bx2]
    bh, bw = body.shape[:2]
    if bh < 60 or bw < 200:
        return 0.0, 0.0, {"candidate_count": 0.0}, []

    gray = cv2.cvtColor(body, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 28, 95)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    strips = [
        (int(bw * 0.02), int(bw * 0.17)),
        (int(bw * 0.83), int(bw * 0.98)),
    ]

    wechat_hits = 0
    qq_hits = 0
    circularities: List[float] = []
    extents: List[float] = []
    boxes: List[Tuple[int, int, int, int, str]] = []

    for sx1, sx2 in strips:
        strip_mask = closed[:, sx1:sx2]
        contours, _ = cv2.findContours(strip_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if not (44 <= cw <= 115 and 44 <= ch <= 115):
                continue
            aspect = cw / float(ch)
            if not (0.80 <= aspect <= 1.25):
                continue

            # 用凸包消除头像内部复杂图案导致的周长锯齿
            hull = cv2.convexHull(cnt)
            area = cv2.contourArea(hull)
            peri = cv2.arcLength(hull, True)
            if peri <= 0 or area < 1300:
                continue

            circularity = (4.0 * math.pi * area) / (peri * peri)
            extent = area / float(cw * ch)

            if extent < 0.65:
                continue

            circularities.append(circularity)
            extents.append(extent)

            if circularity >= 0.87 and extent <= 0.84:
                qq_hits += 1
                label = "qq_circle"
            elif extent >= 0.845 and 0.74 <= circularity < 0.875:
                wechat_hits += 1
                label = "wx_round_rect"
            else:
                label = "ambiguous"

            boxes.append((bx1 + sx1 + x, by1 + y, bx1 + sx1 + x + cw, by1 + y + ch, label))

    total = wechat_hits + qq_hits
    score_wx = 0.0
    score_qq = 0.0
    if total > 0:
        wx_ratio = wechat_hits / float(total)
        qq_ratio = qq_hits / float(total)
        confidence = min(1.0, total / 3.0)
        score_wx = 3.0 * wx_ratio * confidence
        score_qq = 3.0 * qq_ratio * confidence

    stats = {
        "candidate_count": float(len(circularities)),
        "wechat_hits": float(wechat_hits),
        "qq_hits": float(qq_hits),
        "avg_circularity": float(np.mean(circularities)) if circularities else 0.0,
        "avg_extent": float(np.mean(extents)) if extents else 0.0,
    }
    return score_wx, score_qq, stats, boxes


def _analyze_bubbles(
    img: np.ndarray,
    body_roi: Tuple[int, int, int, int],
) -> Tuple[float, float, Dict[str, float]]:
    """
    维度三：己方聊天气泡色彩特征。
    微信绿（浅色 #95EC69 / 深色 #3EB575）为强特征；
    QQ 默认天蓝为弱加分特征（防个性气泡覆盖）。
    """
    bx1, by1, bx2, by2 = body_roi
    rx1 = int(bx2 * 0.28)
    rx2 = int(bx2 * 0.84)
    region = img[by1:by2, rx1:rx2]
    if region.size == 0:
        return 0.0, 0.0, {}

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

    wx_light_mask = cv2.inRange(hsv, np.array([35, 50, 155]), np.array([62, 205, 255]))
    wx_dark_mask = cv2.inRange(hsv, np.array([62, 75, 85]), np.array([86, 215, 205]))
    wx_mask = cv2.bitwise_or(wx_light_mask, wx_dark_mask)

    qq_blue_mask = cv2.inRange(hsv, np.array([92, 85, 130]), np.array([116, 255, 255]))

    total_pixels = float(region.shape[0] * region.shape[1])
    wx_ratio = float(np.count_nonzero(wx_mask)) / total_pixels
    qq_ratio = float(np.count_nonzero(qq_blue_mask)) / total_pixels

    score_wx = 0.0
    if 0.015 <= wx_ratio <= 0.45:
        score_wx = min(3.5, 1.5 + wx_ratio * 15.0)

    score_qq = 0.0
    if 0.015 <= qq_ratio <= 0.45:
        score_qq = min(1.8, 0.6 + qq_ratio * 8.0)

    stats = {
        "wx_green_ratio": round(wx_ratio, 4),
        "qq_blue_ratio": round(qq_ratio, 4),
    }
    return score_wx, score_qq, stats


def _analyze_bottom_bar(
    img: np.ndarray,
    bottom_roi: Tuple[int, int, int, int],
) -> Tuple[float, float, Dict[str, float]]:
    """
    维度二：底部输入栏结构特征。
    通过局部亮度差掩码捕获浅灰底栏上的白色输入框，同时统计单行/双层图标排布。
    """
    x1, y1, x2, y2 = bottom_roi
    bar = img[y1:y2, x1:x2]
    bh, bw = bar.shape[:2]
    if bh < 25 or bw < 200:
        return 0.0, 0.0, {}

    gray = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)

    # 1. 局部亮度差提取宽输入框（解决 #FFFFFF 输入框与 #F7F7F7 底栏 Canny 边缘太弱的问题）
    bg_median = float(np.median(gray))
    diff_mask = (np.abs(gray.astype(np.float32) - bg_median) >= 5.0).astype(np.uint8) * 255
    box_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    diff_closed = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, box_kernel, iterations=1)
    box_contours, _ = cv2.findContours(diff_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    wide_boxes = 0
    for cnt in box_contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        if cw >= bw * 0.38 and int(bh * 0.25) <= ch <= int(bh * 0.85):
            wide_boxes += 1

    # 2. Canny 边缘统计小图标数量与分布层级
    edges = cv2.Canny(gray, 35, 110)
    icon_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, icon_kernel, iterations=1)
    icon_contours, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    small_icons_top = 0
    small_icons_bottom = 0
    mid_y = bh * 0.55

    for cnt in icon_contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        if int(bw * 0.03) <= cw <= int(bw * 0.11) and int(bh * 0.16) <= ch <= int(bh * 0.78):
            if cy + ch * 0.5 < mid_y:
                small_icons_top += 1
            else:
                small_icons_bottom += 1

    # 3. 检查最右侧发送按钮颜色（绿=微信，蓝=QQ）
    right_zone = bar[:, int(bw * 0.80):]
    hsv_right = cv2.cvtColor(right_zone, cv2.COLOR_BGR2HSV)
    rz_pixels = float(right_zone.shape[0] * right_zone.shape[1])
    wx_send_ratio = float(np.count_nonzero(cv2.inRange(hsv_right, np.array([58, 120, 100]), np.array([85, 255, 230])))) / rz_pixels
    qq_send_ratio = float(np.count_nonzero(cv2.inRange(hsv_right, np.array([95, 120, 140]), np.array([115, 255, 255])))) / rz_pixels

    score_wx = 0.0
    score_qq = 0.0

    if wide_boxes >= 1 and small_icons_bottom <= 2:
        score_wx += 1.6
    if small_icons_bottom >= 4 or (small_icons_top + small_icons_bottom) >= 6:
        score_qq += 2.0

    if wx_send_ratio > 0.06:
        score_wx += 1.5
    if qq_send_ratio > 0.06:
        score_qq += 1.2

    stats = {
        "wide_boxes": float(wide_boxes),
        "small_icons_top": float(small_icons_top),
        "small_icons_bottom": float(small_icons_bottom),
        "wx_send_ratio": round(wx_send_ratio, 4),
        "qq_send_ratio": round(qq_send_ratio, 4),
    }
    return score_wx, score_qq, stats


def _analyze_top_bar(
    img: np.ndarray,
    top_roi: Tuple[int, int, int, int],
) -> Tuple[float, float, Dict[str, float]]:
    """
    维度四（前半）：顶栏图标分布特征。
    微信右侧 '...' 使用横向膨胀核合并为 1 个水平簇；
    QQ 右侧常见通话+更多多个独立图标，且中间标题区常有双行状态副标题。
    """
    x1, y1, x2, y2 = top_roi
    bar = img[y1:y2, x1:x2]
    bh, bw = bar.shape[:2]
    if bh < 20 or bw < 200:
        return 0.0, 0.0, {}

    gray = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 95)

    # 右侧区域（82%~98%）：用横向膨胀核 (18, 3) 把微信 '...' 三点连成一个整体簇
    right_edges = edges[:, int(bw * 0.82):int(bw * 0.98)]
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 3))
    dilated = cv2.dilate(right_edges, h_kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    right_clusters = sum(
        1 for c in contours
        if cv2.boundingRect(c)[2] >= 14 and cv2.boundingRect(c)[3] >= 3
    )

    # 中间标题区（25%~75%）：统计垂直方向连续文字段落数
    center_edges = edges[:, int(bw * 0.25):int(bw * 0.75)]
    row_proj = np.mean(center_edges > 0, axis=1)
    active_rows = row_proj > 0.02
    bands = 0
    in_band = False
    for val in active_rows:
        if val and not in_band:
            bands += 1
            in_band = True
        elif not val:
            in_band = False

    score_wx = 0.0
    score_qq = 0.0

    if right_clusters == 1:
        score_wx += 0.8
    elif right_clusters >= 2:
        score_qq += 0.9

    if bands >= 2:
        score_qq += 0.7
    elif bands == 1:
        score_wx += 0.5

    stats = {
        "right_icon_clusters": float(right_clusters),
        "center_text_bands": float(bands),
    }
    return score_wx, score_qq, stats


def _optional_ocr_boost(
    img: np.ndarray,
    top_roi: Tuple[int, int, int, int],
    bottom_roi: Tuple[int, int, int, int],
) -> Tuple[float, float, List[str]]:
    """
    维度四（兜底）：可选轻量 OCR 语义补充。
    仅在系统已安装 rapidocr_onnxruntime 或 pytesseract 时启用；未安装时静默跳过。
    """
    texts: List[str] = []
    crops = [
        img[top_roi[1]:top_roi[3], top_roi[0]:top_roi[2]],
        img[bottom_roi[1]:bottom_roi[3], bottom_roi[0]:bottom_roi[2]],
    ]

    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        ocr = RapidOCR()
        for crop in crops:
            res, _ = ocr(crop)
            if res:
                texts.extend(item[1] for item in res if len(item) >= 2)
    except Exception:
        try:
            import pytesseract  # type: ignore
            for crop in crops:
                txt = pytesseract.image_to_string(crop, lang="chi_sim+eng")
                if txt.strip():
                    texts.append(txt)
        except Exception:
            return 0.0, 0.0, []

    joined = " ".join(texts)
    hits: List[str] = []
    score_wx = 0.0
    score_qq = 0.0

    wx_keywords = ["按住说话", "按住 说话", "Hold to convert", "微信转账", "微信红包"]
    qq_keywords = ["5G在线", "4G在线", "WiFi在线", "iPhone在线", "群主", "管理员", "在线"]

    for kw in wx_keywords:
        if kw in joined:
            hits.append(f"wx:{kw}")
            score_wx += 1.5
    for kw in qq_keywords:
        if kw in joined:
            hits.append(f"qq:{kw}")
            score_qq += 1.2

    return score_wx, score_qq, hits


def _save_debug_visualization(
    img: np.ndarray,
    debug_save_path: str,
    info: DetectionDebugInfo,
    avatar_boxes: List[Tuple[int, int, int, int, str]],
) -> str:
    """在原图副本上绘制 ROI 与头像检测框，保存为 *_debug.png"""
    vis = img.copy()
    cv2.rectangle(vis, (info.top_roi[0], info.top_roi[1]), (info.top_roi[2] - 1, info.top_roi[3]), (255, 160, 0), 2)
    cv2.rectangle(vis, (info.bottom_roi[0], info.bottom_roi[1]), (info.bottom_roi[2] - 1, info.bottom_roi[3]), (220, 0, 220), 2)

    for x1, y1, x2, y2, label in avatar_boxes:
        if label == "wx_round_rect":
            color = (0, 200, 0)
        elif label == "qq_circle":
            color = (255, 80, 0)
        else:
            color = (0, 200, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    summary = f"pred={info.predicted_type} | wx={info.score_wechat:.2f} | qq={info.score_qq:.2f}"
    cv2.putText(vis, summary, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    if not _imwrite_unicode(debug_save_path, vis):
        raise OSError(f"无法写入调试图片: {debug_save_path}")
    return debug_save_path


def detect_chat_app(
    frame: np.ndarray,
    debug: bool = False,
    source_name: str = "frame",
    debug_save_path: Optional[str] = None,
) -> str:
    """
    检测手机端完整截图是否为微信或 QQ 聊天界面。

    Args:
        frame: OpenCV BGR 格式的内存图像
        debug: 是否开启调试输出
        source_name: 调试输出中用于标识图像的名称
        debug_save_path: 调试图的保存路径；未提供时只输出调试信息

    Returns:
        "wechat" | "qq" | "other"
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("frame 必须是非空的 OpenCV 图像数组")

    img = _resize_by_width(frame, target_width=720)
    h, w = img.shape[:2]

    if h / float(w) < 1.25:
        if debug:
            debug_image_path = None
            if debug_save_path is not None:
                debug_image = img.copy()
                cv2.putText(debug_image, "pred=other | non-phone aspect ratio",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                if not _imwrite_unicode(debug_save_path, debug_image):
                    raise OSError(f"无法写入调试图片: {debug_save_path}")
                debug_image_path = debug_save_path
            print(
                f"[DEBUG] {source_name} -> other: 非典型手机竖屏比例 ({w}x{h})\n"
                f"  debug_image={debug_image_path}"
            )
        return "other"

    top_roi, body_roi, bottom_roi, kb_detected = _compute_rois(img)

    wx_avatar, qq_avatar, avatar_stats, avatar_boxes = _analyze_avatars(img, body_roi)
    wx_bubble, qq_bubble, bubble_stats = _analyze_bubbles(img, body_roi)
    wx_bottom, qq_bottom, bottom_stats = _analyze_bottom_bar(img, bottom_roi)
    wx_top, qq_top, top_stats = _analyze_top_bar(img, top_roi)

    bottom_weight = 0.7 if kb_detected else 1.0

    score_wechat = wx_avatar + wx_bubble + wx_bottom * bottom_weight + wx_top
    score_qq = qq_avatar + qq_bubble + qq_bottom * bottom_weight + qq_top

    ocr_hits: List[str] = []
    if abs(score_wechat - score_qq) < 1.5:
        wx_ocr, qq_ocr, ocr_hits = _optional_ocr_boost(img, top_roi, bottom_roi)
        score_wechat += wx_ocr
        score_qq += qq_ocr

    min_score = 2.2
    min_margin = 0.8

    if max(score_wechat, score_qq) < min_score or abs(score_wechat - score_qq) < min_margin:
        predicted = "other"
    elif score_wechat > score_qq:
        predicted = "wechat"
    else:
        predicted = "qq"

    if debug:
        info = DetectionDebugInfo(
            image_size=(w, h),
            keyboard_detected=kb_detected,
            top_roi=top_roi,
            body_roi=body_roi,
            bottom_roi=bottom_roi,
            avatar_stats=avatar_stats,
            bubble_stats=bubble_stats,
            bottom_bar_stats=bottom_stats,
            top_bar_stats=top_stats,
            ocr_hits=ocr_hits,
            score_wechat=round(score_wechat, 3),
            score_qq=round(score_qq, 3),
            predicted_type=predicted,
        )
        if debug_save_path is not None:
            info.debug_image_path = _save_debug_visualization(
                img, debug_save_path, info, avatar_boxes
            )
        print(
            f"[DEBUG] {source_name} -> {predicted}\n"
            f"  size={info.image_size}, keyboard={kb_detected}\n"
            f"  avatar(wx={wx_avatar:.2f}, qq={qq_avatar:.2f}): {avatar_stats}\n"
            f"  bubble(wx={wx_bubble:.2f}, qq={qq_bubble:.2f}): {bubble_stats}\n"
            f"  bottom(wx={wx_bottom:.2f}, qq={qq_bottom:.2f}): {bottom_stats}\n"
            f"  top(wx={wx_top:.2f}, qq={qq_top:.2f}): {top_stats}\n"
            f"  ocr_hits={ocr_hits}\n"
            f"  total: wechat={info.score_wechat}, qq={info.score_qq}\n"
            f"  debug_image={info.debug_image_path}"
        )

    return predicted


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python chat_screenshot_detector.py <图片路径> [--debug]")
        raise SystemExit(1)

    image_path = sys.argv[1]
    is_debug = "--debug" in sys.argv[2:]
    frame = _imread_unicode(image_path)
    if frame is None:
        raise FileNotFoundError(f"无法读取图片文件: {image_path}")
    debug_save_path = (
        f"{os.path.splitext(image_path)[0]}_debug.png" if is_debug else None
    )
    result = detect_chat_app(
        frame,
        debug=is_debug,
        source_name=os.path.basename(image_path),
        debug_save_path=debug_save_path,
    )
    print(result)
