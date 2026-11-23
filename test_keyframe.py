"""在截图文件夹上验证 chat_frame_filter：过滤出滚动聊天的关键帧。"""

from __future__ import annotations

import shutil
from pathlib import Path

from business.chat_frame_filter import filter_chat_keyframes

INPUT_DIR = Path(
    r"f:\video_ocr\artifacts\keyframes\middle_5s\20261121_214204_226749_3c3d991b\frames"
)

INPUT_DIR = Path(
    r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261121_210538_428127_b309888d\frames"
)

OUTPUT_DIR = INPUT_DIR.parent / "chat_keyframes"


def main() -> int:
    if not INPUT_DIR.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{INPUT_DIR}")
    # 输出目录必须为空，重复运行时先清空。
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    kept = filter_chat_keyframes(INPUT_DIR, OUTPUT_DIR)
    total = sum(1 for path in INPUT_DIR.iterdir() if path.is_file())
    print(f"input={INPUT_DIR}")
    print(f"images={total} kept={len(kept)} output={OUTPUT_DIR}")
    for path in kept:
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
