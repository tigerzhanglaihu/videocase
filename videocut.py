
import subprocess
import json
import sys
import shutil
from pathlib import Path


def get_video_duration(video_path: str) -> float:
    print("[1/3] 正在读取视频时长...", flush=True)

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            video_path,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    data = json.loads(result.stdout)
    duration = float(data["format"]["duration"])

    print(f"[1/3] 视频时长：{duration:.2f} 秒", flush=True)
    return duration


def extract_middle(video_path: str, output_path: str):
    video = Path(video_path).resolve()
    output = Path(output_path).resolve()

    print(f"输入文件：{video}", flush=True)
    print(f"输出文件：{output}", flush=True)

    if not video.exists():
        raise FileNotFoundError(f"找不到视频文件：{video}")

    if not shutil.which("ffmpeg"):
        raise RuntimeError("系统找不到 ffmpeg，请检查 PATH")

    if not shutil.which("ffprobe"):
        raise RuntimeError("系统找不到 ffprobe，请检查 PATH")

    duration = get_video_duration(str(video))

    if duration < 5:
        raise ValueError(f"视频不足5秒，当前时长：{duration:.2f}秒")

    start_time = (duration - 5) / 2

    print(f"[2/3] 开始截取：{start_time:.2f} 秒 - {start_time + 5:.2f} 秒", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss", str(start_time),
            "-i", str(video),
            "-t", "5",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-c:a", "aac",
            "-movflags", "+faststart",
            "-stats",
            str(output),
        ],
        check=True,
    )

    print("[3/3] 截取完成", flush=True)
    print(f"输出文件：{output}", flush=True)


if __name__ == "__main__":
    try:
        if len(sys.argv) < 2:
            print("用法：python extract_middle.py input.mp4 [output.mp4]")
            sys.exit(1)

        source = sys.argv[1]
        output = sys.argv[2] if len(sys.argv) > 2 else "middle_5s.mp4"

        extract_middle(source, output)

    except Exception as e:
        print(f"\n执行失败：{type(e).__name__}: {e}", flush=True)
        sys.exit(1)
