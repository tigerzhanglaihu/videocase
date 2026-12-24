"""Per-run keyframe image and manifest output for manual OCR review."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from utils.updown_check import CROPPED_DIR_NAME


class KeyframeRunLog:
    def __init__(self, input_path: Path, root: Path | None = None) -> None:
        artifact_root = root or Path(__file__).resolve().parents[1] / "artifacts" / "keyframes"
        run_id = f"{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
        self.directory = artifact_root / input_path.stem / run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stage_directories = {
            "frames": self.directory / "frames",
            "valid_frames": self.directory / "frames_valid",
            "cropped_frames": self.directory / CROPPED_DIR_NAME,
            "deduplicated_frames": self.directory / "frames_deduplicated",
            "forward_frames": self.directory / "keyframes_forward",
            "reverse_frames": self.directory / "keyframes_reverse",
            "keyframes": self.directory / "keyframes",
            "long_images": self.directory / "long_images",
            "summary": self.directory / "summary",
        }
        for stage_dir in self.stage_directories.values():
            stage_dir.mkdir(parents=True, exist_ok=True)
        self._frames: dict[int, dict[str, Any]] = {}
        self._manifest: dict[str, Any] = {
            "run_id": run_id,
            "input_filename": input_path.name,
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": "running",
            "classification": None,
            "frames": [],
            "artifacts": {},
        }

    def stage_dir(self, name: str) -> Path:
        """Return a run-local directory for one processing stage."""
        try:
            return self.stage_directories[name]
        except KeyError as exc:
            raise ValueError(f"未知的产物阶段：{name}") from exc

    def record_artifact_counts(self) -> None:
        """Record image counts for each stage in the run manifest."""
        for name, directory in self.stage_directories.items():
            image_count = sum(
                1 for path in directory.iterdir()
                if path.is_file()
                and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                and not path.stem.lower().endswith("_debug")
            )
            self._manifest["artifacts"][name] = {
                "directory": directory.name,
                "image_count": image_count,
            }

    def save_frame(self, category: str, frame_index: int, timestamp: float, frame: np.ndarray) -> None:
        record = self._frames.get(frame_index)
        if record is None:
            relative_path = Path("frames") / f"frame_{frame_index:08d}_{timestamp:010.3f}s.jpg"
            frame_path = self.directory / relative_path
            frame_path.parent.mkdir(parents=True, exist_ok=True)
            encoded, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not encoded:
                raise OSError(f"Could not encode keyframe {frame_index} as JPEG.")
            frame_path.write_bytes(buffer.tobytes())
            height, width = frame.shape[:2]
            record = {
                "frame_index": frame_index,
                "timestamp_seconds": round(timestamp, 3),
                "path": relative_path.as_posix(),
                "width": int(width),
                "height": int(height),
                "categories": [],
            }
            self._frames[frame_index] = record
        if category not in record["categories"]:
            record["categories"].append(category)

    def finish(
        self,
        status: str,
        classification: dict[str, Any] | None = None,
        error_type: str | None = None,
    ) -> None:
        self.record_artifact_counts()
        self._manifest["status"] = status
        self._manifest["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        self._manifest["classification"] = classification
        self._manifest["frames"] = sorted(self._frames.values(), key=lambda item: item["frame_index"])
        if error_type:
            self._manifest["error_type"] = error_type
        manifest_path = self.directory / "manifest.json"
        manifest_path.write_text(
            json.dumps(self._manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
