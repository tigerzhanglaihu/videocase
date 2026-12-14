
import json
from pathlib import Path
from utils.chat_summary_rebuilder import rebuild_chat_messages

outpath = Path(
    r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261209_224403_512537_f4eacaca\summary\chat_summary.json"
)
outpath = Path(
    r"F:\video_ocr\artifacts\1a9d9ac108c782ffaaab5ba928e4039f\video_ocr_formal_result.json"
)


# 读取 JSON
data = json.loads(outpath.read_text(encoding="utf-8"))


conversation = data.get("conversation")


# 按时间、发送人、内容输出
for msg in conversation:
    timestamp = msg.get("message_date", "未找到上下文时间")
    if isinstance(timestamp, dict):
        timestamp = timestamp.get("timestamp", "未找到上下文时间")
    sender = msg.get("sender", "未知")
    content = msg.get("content", "")
    source = msg.get("source_file","")
    print(f"{source} {timestamp} {sender}：{content}")

print(f"\n共 {len(conversation)} 条消息")
