"""Run the standalone video OCR pipeline against a local video.

Run from the project directory with the intended environment, for example:
    conda run -n PaddleOCrCPU python test_video.py
    conda run -n PaddleOCrCPU python test_video.py path\to\another.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any


DEFAULT_VIDEO = Path(__file__).resolve().parent / "1a9d9ac108c782ffaaab5ba928e4039f.mp4"


def _version(module_name: str, attribute: str = "__version__") -> str:
    try:
        module = __import__(module_name)
    except Exception as exc:
        return f"unavailable ({type(exc).__name__}: {exc})"
    return str(getattr(module, attribute, "version unknown"))


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    video = result.get("video", {})
    classification = result.get("classification", {})
    quality = result.get("quality", {})
    messages = result.get("messages", [])
    return {
        "video": {
            "path": video.get("path"),
            "duration_seconds": video.get("duration_seconds"),
            "width": video.get("width"),
            "height": video.get("height"),
            "fps": video.get("fps"),
            "frame_count": video.get("frame_count"),
        },
        "classification": classification,
        "processing": result.get("processing"),
        "keyframe_log": result.get("keyframe_log"),
        "keyframe_manifest": result.get("keyframe_manifest"),
        "quality": quality,
        "reconstruction": result.get("reconstruction"),
        "conversation": result.get("conversation", messages),
        "message_count": len(messages),
        "messages": messages,
        "observation_count": len(result.get("observations", [])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Exercise the video_ocr pipeline on a video file.")
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--platform", choices=("WECHAT", "QQ", "TELEGRAM", "GENERIC"))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print(json.dumps({
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "opencv": _version("cv2"),
        "numpy": _version("numpy"),
        "paddleocr": _version("paddleocr"),
        "input": str(args.input.resolve()),
    }, ensure_ascii=False, indent=2))

    if not args.input.is_file():
        print(f"ERROR: input video does not exist: {args.input}", file=sys.stderr)
        return 2

    try:
        from business.video_business import process_video

        result = process_video(
            input_path=args.input,
            platform=args.platform,
            debug=args.debug,
        )
    except Exception as exc:
        print(f"PIPELINE ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    print(json.dumps(_summary(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
