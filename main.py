"""CLI entry point for the standalone video OCR tool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from business.chat_summary import print_conversation_json
from business.video_business import process_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classify and extract content from a video.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("-o", "--output", dest="output_path", type=Path)
    parser.add_argument("--platform", choices=("WECHAT", "QQ", "TELEGRAM", "GENERIC"))
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--print",
        dest="print_conversation",
        action="store_true",
        help="Print the recognized conversation after writing the JSON output (requires -o).",
    )
    frame_mode = parser.add_mutually_exclusive_group()
    frame_mode.add_argument(
        "--keyframe-experiment",
        action="store_true",
        help="Run experimental visual keyframe selection with alignment-driven supplementation.",
    )
    frame_mode.add_argument(
        "--compare-keyframes",
        action="store_true",
        help="Run full OCR and keyframe OCR, then compare keyframe recall against the baseline.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.print_conversation and not args.output_path:
        parser.error("--print requires -o/--output so the conversation can be read from JSON.")

    result = process_video(
        args.input_path,
        platform=args.platform,
        debugflag=args.debug,
        keyframe_experiment=args.keyframe_experiment,
        compare_keyframes=args.compare_keyframes,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_path:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(rendered + "\n", encoding="utf-8")
        if args.print_conversation:
            print_conversation_json(args.output_path)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
