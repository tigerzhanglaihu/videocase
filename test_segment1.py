"""第一阶段的冒烟测试：从视频中提取三张分类帧。"""

from __future__ import annotations

import sys
from pathlib import Path

import utils.video
from business.classifier_frames import extract_classifier_frames
from utils.run_artifacts import KeyframeRunLog

PROJECT_ROOT = Path(__file__).resolve().parent
VIDEO_PATH = PROJECT_ROOT / "middle_5s.mp4"


def main() -> int:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Test video not found: {VIDEO_PATH}")
    info = utils.video.extract_video_info(VIDEO_PATH)
    video = {"fps": info["fps"], "frame_count": info["total_frames"]}

    # 第一步：提取分类帧，返回 (Classification, frames, observations)
    run_log = KeyframeRunLog(VIDEO_PATH)
    classification, frames, observations = extract_classifier_frames(VIDEO_PATH, video, run_log)
    run_log.finish("completed", classification.to_dict())
    print(f"OK: type={classification.type} confidence={classification.confidence:.4f}")
    print(f"frames={[index for index, _, _ in frames]} observations={sorted(observations)}")
    print(f"run dir: {run_log.directory}")

if __name__ == "__main__":
    sys.exit(main())
