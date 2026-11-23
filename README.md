# video_ocr

独立的视频录屏识别 CLI。分类前读取视频元数据，并在时长 40%、50%、60% 位置提取最多三张有效画面。项目自有 OCR 与聊天气泡检测逐张识别；聊天内容需达到分类帧的严格多数才进入 CHAT 流程。只有通过闸门后才加载 Profile 并进行全视频采样。

```powershell
python main.py input.mp4
python main.py input.mp4 --type CHAT --platform WECHAT
python main.py input.mov --type CHAT
python main.py input.mp4 --type CHAT --keyframe-experiment
python main.py input.mp4 --type CHAT --compare-keyframes --output comparison.json
```

默认模式对全部配置采样帧执行 OCR。`--keyframe-experiment` 启用实验筛帧，并在文字对齐出现未解决区间时从原采样帧补识别；`--compare-keyframes` 同时执行全量基准与实验流程，返回基于全量 OCR 的消息匹配率和两种流程的 OCR 帧数。该匹配率是算法对照指标，不是人工标注的真实召回率。图像预分析只负责筛选 OCR 候选帧，不提供消息全局坐标；消息坐标仍由 `utils.align` 根据 OCR 文字匹配计算。

`utils.chat_recognition` 在本项目内实现聊天气泡检测、OCR 框归组、左右归属及可见时间文本提取。该实现不导入 `case_engine`，也不复制其源码文件。

每次运行会在 `artifacts/keyframes/<视频名>/<运行编号>/` 保存分类帧和 CHAT 分析采样帧，并生成 `manifest.json`，记录帧号、时间戳、尺寸及用途。分类帧之后被分析流程复用时，只保存一张图，并在清单中记录两种用途。

CHAT 处理分成两个阶段：先完成所有采样帧的独立识别，再做跨帧关联和最终排序。观察记录分别保存 `frame_id` / `video_time`、消息 `screen_y`、消息自身的 `message_time` 和 `time_status`；无法识别的消息时间为 `null` / `UNKNOWN`。时间分隔符作为单独的 `date_separators` 上下文，不混进消息文本。平铺的 `utils/text_matching.py`、`utils/message_time.py`、`utils/ui_filter.py`、`utils/message_associator.py` 和 `utils/conversation_ordering.py` 分别负责文本匹配、可见时间解析、固定 UI 过滤、跨帧关联和时间/帧序排序；`conversation_reconstructor.py` 编排第二阶段。输出保留逐帧 `observations`，并额外提供重建后的 `conversation`（旧版 `messages` 字段保留兼容）。同一消息时间冲突会保留原始观察，标记 `CONFLICT`，不覆盖选择。未知时间可由同帧已知时间邻居提供相对插入位置，但不会生成虚构发送时间。视频观察时间不会作为消息发送时间。

也可独立对已经抽出的截图目录筛选聊天滚动关键帧，不会接入视频 OCR 流程：

```python
from business.chat_frame_filter import filter_chat_keyframes

keyframes = filter_chat_keyframes("./frames", "./keyframes")
```

输入图片按文件名自然排序。输出目录必须为空；无法解码的图片会复制保留并跳过本帧锚点更新。

可通过 `utils.classifier.register_vision_classifier` 注册可选视觉模型，用于区分没有命中聊天 OCR 的 DOCUMENT、WEB、OTHER，并为聊天类型提供平台提示。未注册模型且三帧均未检出聊天消息时，返回 UNKNOWN 并停止聊天采样。手动指定 `--type` 会跳过三帧分类；手动指定 CHAT 未指定平台时使用 GENERIC Profile。

## 部署 OCR HTTP Router

在部署机器 `172.17.143.210` 上，从项目目录配置服务密钥并启动：

```powershell
$env:PADDLE_OCR_API_KEY = "替换为双方约定的强随机密钥"
$env:PADDLE_OCR_ALLOWED_CLIENT_IPS = "172.17.231.228"
python router.py
```

Router 监听 `0.0.0.0:8010`。需在部署机器防火墙放行 TCP `8010`，来源限定为 `172.17.231.228`；调用端请求 `http://172.17.143.210:8010/api/ocr/recognize`，并携带 `Authorization: Bearer <双方约定的密钥>` 及 multipart 图片字段 `file`。服务端同时校验直连来源 IP 和 Bearer 密钥；通过反向代理时应确保应用看到的 `request.client.host` 是实际调用端地址。
