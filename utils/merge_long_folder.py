from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from utils.frame_sort import frame_file_sort_key


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"文件夹不存在: {folder}")
    return sorted((p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                  key=frame_file_sort_key)


def read_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"无法读取图片: {path}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"保存图片失败: {path}")


def normalize_width(image: np.ndarray, width: int) -> np.ndarray:
    if image.shape[1] == width:
        return image
    scale = width / image.shape[1]
    height = max(1, round(image.shape[0] * scale))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA
                      if scale < 1 else cv2.INTER_LINEAR)


def detect_bubbles(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """默认检测常见绿色和白色气泡；可替换为项目已有的检测器。"""
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([35, 35, 60], np.uint8),
                        np.array([95, 255, 255], np.uint8))
    white = cv2.inRange(hsv, np.array([0, 0, 205], np.uint8),
                        np.array([180, 55, 255], np.uint8))
    mask = cv2.bitwise_or(green, white)
    mask[:int(height * .08), :] = 0
    mask[int(height * .90):, :] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < width * .12 or w > width * .96 or h < 20 or h > height * .25:
            continue
        if w * h >= 500:
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda box: box[1])


@dataclass
class Anchor:
    y: int
    crop: np.ndarray


def get_anchor_regions(image: np.ndarray, scroll_type: str,
                       anchor_count: int = 3) -> list[Anchor]:
    height, width = image.shape[:2]
    boxes = []
    for _, y, _, h in detect_bubbles(image):
        y1, y2 = max(0, y), min(height, y + h)
        if y2 > y1:
            boxes.append((y1, y2))
    boxes.sort()
    selected = boxes[:anchor_count] if scroll_type == "up" else boxes[-anchor_count:]
    return [Anchor(y, image[y:y + h, :].copy()) for y, h in selected]


def _match_anchor_candidates(main: np.ndarray, template: np.ndarray,
                             threshold: float, limit: int = 12) -> list[dict[str, Any]]:
    main_h, main_w = main.shape[:2]
    th, tw = template.shape[:2]
    if th < 2 or th > main_h:
        return []
    if tw != main_w:
        template = cv2.resize(template, (main_w, th), interpolation=cv2.INTER_AREA)
    result = cv2.matchTemplate(cv2.cvtColor(main, cv2.COLOR_BGR2GRAY),
                               cv2.cvtColor(template, cv2.COLOR_BGR2GRAY),
                               cv2.TM_CCOEFF_NORMED)
    candidates = []
    suppression = max(8, th // 3)
    for _ in range(limit):
        _, score, _, location = cv2.minMaxLoc(result)
        if not np.isfinite(score) or score < threshold:
            break
        y = int(location[1])
        candidates.append({"match_y": y, "score": float(score)})
        y1, y2 = max(0, y - suppression), min(result.shape[0], y + suppression + 1)
        result[y1:y2, :] = -1
    return candidates


def match_images(main_image: np.ndarray, secondary_image: np.ndarray,
                 scroll_type: str, threshold: float,
                 anchor_count: int, max_offset_deviation: int = 15) -> dict[str, Any]:
    secondary = normalize_width(secondary_image, main_image.shape[1])
    anchors = get_anchor_regions(secondary, scroll_type, anchor_count)
    if len(anchors) < 2:
        return {"success": False, "reason": "次序列图可用气泡锚点不足", "matches": []}

    anchor_candidates = []
    for anchor in anchors:
        anchor_candidates.append({"source_y": anchor.y, "height": anchor.crop.shape[0],
                                  "candidates": _match_anchor_candidates(
                                      main_image, anchor.crop, threshold)})
    offsets = sorted({candidate["match_y"] - item["source_y"]
                      for item in anchor_candidates for candidate in item["candidates"]})
    valid_combinations = []
    for proposed_offset in offsets:
        selected = []
        for item in anchor_candidates:
            near = [candidate for candidate in item["candidates"]
                    if abs(candidate["match_y"] - item["source_y"] - proposed_offset)
                    <= max_offset_deviation]
            if near:
                best = max(near, key=lambda candidate: candidate["score"])
                selected.append({"source_y": item["source_y"],
                                 "match_y": best["match_y"],
                                 "height": item["height"],
                                 "offset": best["match_y"] - item["source_y"],
                                 "score": round(best["score"], 5), "accepted": True})
        if len(selected) < 2:
            continue
        offset = int(round(float(np.median([m["offset"] for m in selected]))))
        deviations = [abs(m["offset"] - offset) for m in selected]
        if max(deviations) > max_offset_deviation:
            continue
        ordered = sorted(selected, key=lambda m: m["source_y"])
        gaps_valid = all(
            curr["match_y"] > prev["match_y"] and
            abs((curr["source_y"] - prev["source_y"]) -
                (curr["match_y"] - prev["match_y"])) <= max_offset_deviation * 2
            for prev, curr in zip(ordered, ordered[1:])
        )
        if not gaps_valid:
            continue
        mean_score = float(np.mean([m["score"] for m in selected]))
        valid_combinations.append({"offset": offset, "matches": selected,
                                   "score": mean_score,
                                   "max_deviation": max(deviations)})
    if not valid_combinations:
        return {"success": False, "reason": "没有找到偏移和间距一致的锚点组合",
                "score": 0.0, "anchor_candidates": anchor_candidates}
    best = min(valid_combinations,
               key=lambda candidate: (candidate["max_deviation"], -candidate["score"]))
    return {"success": True, **best, "anchor_candidates": anchor_candidates}


def merge_matched(main_image: np.ndarray, secondary_image: np.ndarray,
                  scroll_type: str, result: dict[str, Any]) -> tuple[np.ndarray | None, dict[str, Any]]:
    secondary = normalize_width(secondary_image, main_image.shape[1])
    main_h, secondary_h = main_image.shape[0], secondary.shape[0]
    offset = int(result["offset"])  # main_y = secondary_y + offset
    if scroll_type == "down":
        overlap_end = min(secondary_h, main_h - offset)
        if overlap_end <= 0 or overlap_end >= secondary_h:
            return None, {**result, "success": False, "reason": "没有可拼接的新增底部区域"}
        added = secondary[overlap_end:, :]
        merged = np.vstack((main_image, added))
        overlap_height = overlap_end
    else:
        new_end = min(secondary_h, -offset)
        if new_end <= 0:
            return None, {**result, "success": False, "reason": "没有可拼接的新增顶部区域"}
        added = secondary[:new_end, :]
        merged = np.vstack((added, main_image))
        overlap_height = secondary_h - new_end
    return merged, {**result, "success": True, "added_height": int(added.shape[0]),
                    "overlap_height": int(overlap_height)}


def save_debug(debug_dir: Path, name: str, data: dict[str, Any]) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    with (debug_dir / f"{name}.json").open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def save_match_visual(debug_path: Path, main: np.ndarray, secondary: np.ndarray,
                      result: dict[str, Any]) -> None:
    debug_path.mkdir(parents=True, exist_ok=True)
    secondary_view = normalize_width(secondary, main.shape[1]).copy()
    main_view = main.copy()
    for item in result.get("matches", []):
        color = (0, 220, 0)
        y, h = int(item["source_y"]), int(item.get("height", 3))
        cv2.rectangle(secondary_view, (0, y),
                      (secondary_view.shape[1] - 1, min(secondary_view.shape[0] - 1, y + h)),
                      color, 3)
        my = int(item["match_y"])
        cv2.rectangle(main_view, (0, my),
                      (main_view.shape[1] - 1, min(main_view.shape[0] - 1, my + h)),
                      color, 3)
        cv2.putText(secondary_view, f"{item['score']:.3f} y={y}", (8, max(20, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
        cv2.putText(main_view, f"{item['score']:.3f} y={my}", (8, max(20, my - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    save_image(debug_path / "secondary_match.jpg", secondary_view)
    save_image(debug_path / "main_match.jpg", main_view)


def _try_merge(main: dict[str, Any], secondary: dict[str, Any], scroll_type: str,
               threshold: float, anchor_count: int) -> tuple[np.ndarray | None, dict[str, Any]]:
    result = match_images(main["image"], secondary["image"], scroll_type,
                          threshold, anchor_count)
    if not result["success"]:
        return None, result
    return merge_matched(main["image"], secondary["image"], scroll_type, result)


def merge_long_folder(main_image_path: str | Path, secondary_folder: str | Path,
                      scroll_type: str, output_path: str | Path,
                      debug: bool = False, threshold: float = 0.82,
                      anchor_count: int = 3) -> list[Path]:
    if scroll_type not in {"up", "down"}:
        raise ValueError("scroll_type 必须是 up 或 down")
    if not 0 < threshold <= 1:
        raise ValueError("threshold 必须在 0 到 1 之间")
    main_dir, secondary_dir, output_dir = map(Path, (main_image_path, secondary_folder, output_path))
    main_paths, secondary_paths = image_files(main_dir), image_files(secondary_dir)
    if not main_paths:
        raise ValueError(f"主序列长图为空: {main_dir}")
    if not secondary_paths:
        raise ValueError(f"次序列截图为空: {secondary_dir}")
    resolved_output = output_dir.resolve()
    if resolved_output in {main_dir.resolve(), secondary_dir.resolve()}:
        raise ValueError("输出目录不能与输入目录相同")

    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = output_dir / "debug"
    round1_matches_dir = debug_dir / "round1_matches"
    round1_merged_dir = debug_dir / "round1_merged"
    round2_matches_dir = debug_dir / "round2_matches"
    round2_merged_dir = debug_dir / "round2_merged"
    final_dir = output_dir / "final"
    mains = [{"name": p.name, "image": read_image(p)} for p in main_paths]
    round1_debug = []

    # 第一轮：每张次序列截图只选择所有当前主图中的最佳合格匹配并合并一次。
    for index, path in enumerate(secondary_paths, 1):
        secondary = {"name": path.name, "image": read_image(path)}
        candidates = []
        for main_index, main in enumerate(mains):
            merged, result = _try_merge(main, secondary, scroll_type, threshold, anchor_count)
            candidates.append({"main": main["name"], "score": result.get("score", 0.0),
                               "success": result.get("success", False), "result": result,
                               "main_index": main_index, "merged_image": merged})
            if debug:
                candidate_dir = round1_matches_dir / f"secondary_{index:04d}_main_{main_index + 1:04d}"
                save_match_visual(candidate_dir, main["image"], secondary["image"], result)
        qualified = [c for c in candidates if c["success"]]
        chosen = max(qualified, key=lambda c: c["score"]) if qualified else None
        if chosen:
            mains[chosen["main_index"]]["image"] = chosen["merged_image"]
            if debug:
                save_image(round1_merged_dir / f"round1_{index:04d}.jpg", chosen["merged_image"])
            event = {"round": 1, "secondary": path.name, "chosen_main": chosen["main"],
                     "score": chosen["score"], "merge": chosen["result"],
                     "candidates": [{k: v for k, v in c.items() if k not in {"merged_image", "main_index"}}
                                    for c in candidates]}
        else:
            event = {"round": 1, "secondary": path.name, "chosen_main": None,
                     "reason": "没有达到阈值且可拼接的主图", "candidates": [
                         {k: v for k, v in c.items() if k not in {"merged_image", "main_index"}}
                         for c in candidates]}
        round1_debug.append(event)

    if debug:
        save_debug(debug_dir, "round1_candidates", {"screenshots": round1_debug})

    # 第二轮：反复合并集合中的长图，直到完整一轮配对都无合并。
    round_index = 0
    while len(mains) > 1:
        round_index += 1
        merged_this_round = False
        pair_index = 0
        i = 0
        while i < len(mains) and not merged_this_round:
            j = i + 1
            while j < len(mains):
                pair_index += 1
                attempts = []
                for main_index, secondary_index in ((i, j), (j, i)):
                    merged, result = _try_merge(mains[main_index], mains[secondary_index],
                                                scroll_type, threshold, anchor_count)
                    attempts.append({"main_index": main_index, "secondary_index": secondary_index,
                                     "merged_image": merged, "result": result})
                    if debug:
                        attempt_dir = round2_matches_dir / (
                            f"iteration_{round_index:03d}_pair_{pair_index:04d}_"
                            f"direction_{len(attempts)}")
                        save_match_visual(attempt_dir, mains[main_index]["image"],
                                          mains[secondary_index]["image"], result)
                valid_attempts = [attempt for attempt in attempts if attempt["merged_image"] is not None]
                chosen_attempt = max(valid_attempts,
                                     key=lambda attempt: attempt["result"].get("score", 0.0),
                                     default=None)
                event = {"round": 2, "iteration": round_index, "pair": pair_index,
                         "images": [mains[i]["name"], mains[j]["name"]],
                         "attempts": [{"main": mains[a["main_index"]]["name"],
                                       "secondary": mains[a["secondary_index"]]["name"],
                                       "result": a["result"],
                                       "success": a["merged_image"] is not None}
                                      for a in attempts],
                         "chosen_direction": ("forward" if chosen_attempt and chosen_attempt["main_index"] == i
                                              else "reverse" if chosen_attempt else None)}
                if chosen_attempt is not None:
                    merged = chosen_attempt["merged_image"]
                    main_index, secondary_index = chosen_attempt["main_index"], chosen_attempt["secondary_index"]
                    if debug:
                        save_image(round2_merged_dir /
                                   f"iteration_{round_index:03d}_pair_{pair_index:04d}.jpg", merged)
                    low_index, high_index = sorted((main_index, secondary_index))
                    merged_name = f"{mains[main_index]['name']}+{mains[secondary_index]['name']}"
                    mains[low_index] = {"name": merged_name, "image": merged}
                    del mains[high_index]
                    i = low_index
                    merged_this_round = True
                    break
                j += 1
            if not merged_this_round:
                i += 1
        if not merged_this_round:
            break

    outputs = []
    for index, item in enumerate(mains, 1):
        target = final_dir / f"merged_{index:04d}.jpg"
        save_image(target, item["image"])
        outputs.append(target)
    if debug:
        save_debug(debug_dir, "summary", {"scroll_type": scroll_type, "threshold": threshold,
                                           "outputs": [p.name for p in outputs],
                                           "remaining_images": [m["name"] for m in mains]})
    return outputs


if __name__ == "__main__":
    merge_long_folder(
        main_image_path=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\keyframes_reverse",
        secondary_folder=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\long_images",
        scroll_type="up",
        output_path=r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261206_123011_789149_12691af4\last_images",
        debug=True,
    )
