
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


# 按时间、发送人、内容输出（兼容新旧 schema：新输出用 timestamp，旧输出用 message_date）
for msg in conversation:
    timestamp = msg.get("timestamp")
    if not timestamp or timestamp == "未找到上下文时间":
        message_date = msg.get("message_date")
        if isinstance(message_date, dict):
            timestamp = message_date.get("timestamp") or "未找到上下文时间"
        else:
            timestamp = "未找到上下文时间"
    sender = msg.get("sender", "未知")
    content = msg.get("content", "")
    source = msg.get("source_file", "")
    print(f"{source} {timestamp} {sender}：{content}")

print(f"\n共 {len(conversation)} 条消息")
