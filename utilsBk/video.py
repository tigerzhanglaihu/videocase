# 从视频中提取信息，时间，并给出三张帧

import cv2
from pathlib import Path
from typing import Any


def extract_video_info(video_path: Path) -> dict[str, Any]:
    """
    Extract video information and save three representative frames.

    Args:
        video_path: Path to the input video.

    Returns:
        Video information and three extracted frame paths.
    """
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid video information.")

        # Video dimensions
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Video duration
        duration = total_frames / fps

        # Create artifacts directory
        artifacts_dir = video_path.parent / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Extract three representative frames
        frame_positions = {
            "first": 0,
            "middle": total_frames // 2,
            "last": total_frames - 1,
        }

        frames = {}

        for name, frame_index in frame_positions.items():
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()

            if not ret:
                raise ValueError(
                    f"Failed to read frame: {frame_index}"
                )

            frame_path = artifacts_dir / f"{name}.jpg"

            success = cv2.imwrite(str(frame_path), frame)

            if not success:
                raise IOError(f"Failed to save frame: {frame_path}")

            frames[name] = str(frame_path)

        return {
            "video_path": str(video_path),
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration": duration,
            "frames": frames,
        }

    finally:
        cap.release()
