"""Measure one selected bidirectional chat-frame filter implementation."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger

from business.chat_frame_filter import (
    IMAGE_EXTENSIONS,
    _frame_identity,
    filter_chat_keyframes_bidirectional,
    filter_chat_keyframes_forward,
    filter_chat_keyframes_reverse,
    merge_bidirectional_keyframes,
)
from utils.chat_frame import read_image
from utils.chat_recognition import observe_chat_frame_visual
from utils.ocr_frame import is_chat_observation
from utils.frame_sort import frame_file_sort_key


def _legacy_bidirectional_filter(input_dir: Path) -> list[str]:
    """Run the pre-optimization pipeline and return merged frame names."""
    images = sorted(
        (path for path in input_dir.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=frame_file_sort_key,
    )
    if not images:
        raise ValueError(f"目录中没有图片：{input_dir}")

    with tempfile.TemporaryDirectory(prefix="chat_frame_benchmark_legacy_") as temp:
        work_dir = Path(temp)
        chat_dir = work_dir / "chat"
        forward_dir = work_dir / "forward"
        reverse_dir = work_dir / "reverse"
        merged_dir = work_dir / "merged"
        for directory in (chat_dir, forward_dir, reverse_dir, merged_dir):
            directory.mkdir()

        chat_count = 0
        for order_index, image_path in enumerate(images):
            try:
                image = read_image(image_path)
            except ValueError:
                logger.warning("frame={} unreadable=True decision=drop", image_path.name)
                continue
            frame_index, timestamp = _frame_identity(image_path, order_index)
            observation = observe_chat_frame_visual(image, frame_index, timestamp)
            if not is_chat_observation(observation, image.shape, source=image_path.name):
                logger.info("frame={} chat=False messages={} decision=drop",
                            image_path.name, len(observation.get("messages", [])))
                continue
            shutil.copy2(image_path, chat_dir / image_path.name)
            chat_count += 1
        if chat_count == 0:
            raise ValueError(f"没有识别到聊天帧：{input_dir}")

        forward = filter_chat_keyframes_forward(
            chat_dir, forward_dir, _chat_frames_prevalidated=True
        )
        reverse = filter_chat_keyframes_reverse(
            chat_dir, reverse_dir, _chat_frames_prevalidated=True
        )
        merged = merge_bidirectional_keyframes(forward_dir, reverse_dir, merged_dir)
        return [path.name for path in merged]


def _run_legacy(input_dir: Path) -> tuple[float, list[str]]:
    started = time.perf_counter()
    names = _legacy_bidirectional_filter(input_dir)
    return time.perf_counter() - started, names


def _run_optimized(input_dir: Path, output_dir: Path) -> tuple[float, list[str]]:
    started = time.perf_counter()
    merged = filter_chat_keyframes_bidirectional(input_dir, output_dir)
    elapsed = time.perf_counter() - started
    return elapsed, [path.name for path in merged]


def benchmark(
    input_dir: Path,
    type: str = "opt",
    output_dir: Path | None = None,
) -> int:
    if type not in {"legacy", "opt"}:
        raise ValueError("type 必须是 'legacy' 或 'opt'")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{input_dir}")

    if type == "legacy":
        elapsed, _ = _run_legacy(input_dir)
    else:
        target_dir = output_dir or input_dir.parent / f"{input_dir.name}_benchmark_optimized"
        target_dir = target_dir.expanduser().resolve()
        elapsed, _ = _run_optimized(input_dir, target_dir)
        print(f"output_dir: {target_dir}")
    print(f"{type}: {elapsed:.3f}s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="包含视频截图的目录")
    parser.add_argument("--type", choices=("legacy", "opt"), default="opt",
                        help="选择旧版 legacy 或优化版 opt，默认 opt")
    parser.add_argument("--output-dir", type=Path,
                        help="优化版结果目录；默认写入输入目录同级的 benchmark 输出目录")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else None
    return benchmark(args.input_dir.expanduser().resolve(), args.type, output_dir)



if __name__ == "__main__":
    raise SystemExit(main())
