from pathlib import Path
import cv2
import numpy as np


def draw_boxes_on_video_frame(
    video_path: str | Path,
    data: dict,
    target_content: str | None = None,
    output_path: str | Path | None = None,
    box_color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    draw_labels: bool = False,
) -> np.ndarray:
    """
    从视频中提取指定帧，并在对应 position 位置绘制矩形框。

    参数:
        video_path: 视频文件路径
        data: 包含 'source' 和 'messages' 的字典
        target_content: 若指定（如 "有空看看"），仅绘制 content 完全匹配的框；为 None 时绘制全部
        output_path: 可选，保存输出图片的路径（如 'output.jpg'）
        box_color: BGR 颜色元组，默认红色 (0, 0, 255)
        thickness: 边框线宽
        draw_labels: 是否在框上方绘制消息文本（默认 False，仅画框）

    返回:
        绘制后的图像 numpy 数组 (BGR 格式)
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频文件: {video_path}")

    try:
        source = data.get("source", {})
        frame_index = source.get("frame_index")
        timestamp_seconds = source.get("timestamp_seconds")

        frame = None

        # 1. 优先按 frame_index（0-based）精准定位
        if frame_index is not None:
            frame_index = int(frame_index)
            if frame_index < 0:
                raise IndexError(f"frame_index ({frame_index}) 不能小于 0")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 0 and frame_index >= total_frames:
                raise IndexError(
                    f"frame_index ({frame_index}) 超出视频总帧数 ({total_frames})"
                )
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()
            if not ret:
                frame = None

        # 2. 若按帧索引读取失败但有 timestamp_seconds，则按时间戳定位
        if frame is None and timestamp_seconds is not None:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp_seconds) * 1000.0)
            ret, frame = cap.read()
            if not ret:
                frame = None

        # 3. 随机定位失败时，从新的视频流顺序解码到指定帧。
        # 某些 MP4 编码/索引下，CAP_PROP_POS_FRAMES 和 CAP_PROP_POS_MSEC
        # 都可能无法直接跳转，但从头解码仍可读取目标帧。
        if frame is None and frame_index is not None:
            cap.release()
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                for _ in range(frame_index + 1):
                    ret, frame = cap.read()
                    if not ret:
                        frame = None
                        break

        if frame is None:
            raise RuntimeError(
                "未能从视频中读取到目标帧 "
                f"(frame_index={frame_index}, timestamp_seconds={timestamp_seconds})"
            )

        h_img, w_img = frame.shape[:2]
        src_w = source.get("width", w_img)
        src_h = source.get("height", h_img)

        # 如果视频帧分辨率与 JSON 中的 width/height 不一致，按比例缩放坐标
        scale_x = w_img / src_w if src_w else 1.0
        scale_y = h_img / src_h if src_h else 1.0

        # 4. 筛选并绘制目标 messages 的 position: [x, y, w, h]
        for msg in data.get("messages", []):
            if target_content is not None and msg.get("content") != target_content:
                continue

            pos = msg.get("position")
            if not pos or len(pos) != 4:
                continue

            x, y, w, h = pos
            x1 = max(0, int(round(x * scale_x)))
            y1 = max(0, int(round(y * scale_y)))
            x2 = min(w_img - 1, int(round((x + w) * scale_x)))
            y2 = min(h_img - 1, int(round((y + h) * scale_y)))

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

            if draw_labels:
                label = f"{msg.get('sender', '')}: {msg.get('content', '')}".strip(": ")
                if label:
                    text_y = y1 - 6 if y1 - 6 > 12 else y2 + 16
                    cv2.putText(
                        frame,
                        label,
                        (x1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        box_color,
                        1,
                        cv2.LINE_AA,
                    )

        if output_path is not None:
            out_path = Path(output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            success = cv2.imwrite(str(out_path), frame)
            if not success:
                raise IOError(f"保存图片失败: {out_path}")

        return frame
    finally:
        cap.release()


if __name__ == "__main__":
    sample_data = {'source': {'file_name': 'frame_00000225_000008.075s.jpg', 'platform': 'wechat', 'width': 592, 'height': 1280, 'frame_index': 225, 'timestamp_seconds': 8.075}, 'messages': [{'sender': '我', 'timestamp': '2026-09-28 16:04:00', 'content': '[图片]', 'position': [205, 252, 296, 223], 'msg_type': 'image'}, {'sender': '嗡嗡嗡', 'timestamp': '2026-09-28 16:04:00', 'content': '又满了？', 'position': [0, 492, 592, 68], 'msg_type': 'text'}, {'sender': '嗡嗡嗡', 'timestamp': '2026-09-28 16:04:00', 'content': '嗡总，硬盘彻底满了，你看是再删一', 'position': [108, 592, 357, 29], 'msg_type': 'text'}, {'sender': '嗡嗡嗡', 'timestamp': '2026-09-28 16:04:00', 'content': '些文件还是扩一下', 'position': [108, 621, 190, 33], 'msg_type': 'text'}, {'sender': '我', 'timestamp': '2026-09-28 16:04:00', 'content': '我看登陆的人不是很多', 'position': [250, 705, 232, 27], 'msg_type': 'text'}, {'sender': '嗡嗡嗡', 'timestamp': '2026-09-28 16:04:00', 'content': '删吧，满一年的都能删', 'position': [106, 785, 232, 28], 'msg_type': 'text'}, {'sender': '我', 'timestamp': '2026-09-28 16:04:00', 'content': '我清理一下。', 'position': [349, 862, 134, 33], 'msg_type': 'text'}, {'sender': '我', 'timestamp': '2026-09-28 16:04:00', 'content': '行，', 'position': [301, 868, 39, 25], 'msg_type': 'text'}, {'sender': '嗡嗡嗡', 'timestamp': '2026-09-28 16:04:00', 'content': '老扩也没钱了', 'position': [0, 925, 592, 68], 'msg_type': 'text'}, {'sender': '嗡嗡嗡', 'timestamp': '2026-09-28 16:06:00', 'content': '辛苦，最近有机会来北京没，哈哈哈', 'position': [104, 1085, 374, 30], 'msg_type': 'text'}]}

    # 只画 "有空看看" 的位置: [388, 1067, 97, 28] -> (388, 1067) 到 (485, 1095)
    img = draw_boxes_on_video_frame(
        video_path=r"F:\video_ocr\1a9d9ac108c782ffaaab5ba928e4039f.mp4",
        data=sample_data,
        target_content="辛苦，最近有机会来北京没，哈哈哈",
        output_path="frame_00000423_youkongkankan.jpg",
    )
    print("输出图像尺寸 (H, W, C):", img.shape)
