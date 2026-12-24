# video_ocr 代码审阅报告

审阅日期为 2026-12-17。范围为 `F:\video_ocr` 当前工作区，基于 Git 提交 `1ff1223` 和审阅开始时已暂存的 6 个文件。统计到 47 个 Python 文件，约 1.48 万行，含测试、注释和空行。重点追踪视频命令行和图片 HTTP 接口，辅助脚本按调用关系抽查。未读取日志、录屏、图片、已有报告或业务输出，未运行程序、编译或测试。

## 结论

优先修复 HTTP 密钥校验和识别原文日志，再处理视频时序、裁剪和错误传播。现有代码可以追踪消息对应的原始帧，也保留了时间冲突信息。但在修复以下问题前，调用方不能仅凭 `COMPLETED` 判断录屏内容完整，也不能直接把相对日期解析结果当作录制当天的时间。

## 两条实际调用链

| 入口 | 处理路径 | 输出 |
| --- | --- | --- |
| [main.py](main.py) | [process_video](business/video_business.py#L36) 接收本地 MP4/MOV，检查元数据、分类，识别聊天视频 | 标准输出或 `-o` 指定的 JSON。另存各阶段文件、汇总和运行清单 |
| [router.py](router.py#L41) | `POST /api/ocr/recognize` 接收 multipart 的 `file` 或 `image`，检查来源 IP 和请求头，调用 [recognize_image](business/paddleocr_bussiness_main.py#L25) | `items` 数组，每行包括四点坐标、文字和可空置信度。错误分为 401、403、422、500 |

视频主流程在本地执行 PaddleOCR。HTTP 接口只做单图行识别。目录中未见 Vue 前端、视频上传路由、异步任务队列或数据库持久化代码。

### 视频处理过程

1. [视频分类](business/classifier_frames.py#L62) 通常在 20%、50%、80% 处抽帧，首个微信或 QQ 命中即停止，未命中返回 `NON_CHAT` 并跳过提取。文件顶部的 40%、50%、60% 注释与当前实现不一致。
2. [FFmpeg 抽帧](utils/video_ffmpeg.py#L293) 按平台配置采样，当前各配置均为每秒 10 帧。结合清晰度和垂直位移选择关键帧，必要时按源帧率局部补采。
3. [业务编排](business/video_business.py#L104) 去除模糊帧及非聊天帧，再用感知哈希与上一张保留图比较，相似度大于 0.95 时去重。随后双向筛帧，数量多的一组作为主序列，平局选 down。
4. [长图拼接](utils/merge_long_image.py#L521) 对主序列相邻帧做重叠匹配，无法衔接时另起一段，并记录长图纵坐标到源帧的映射。主序列按长图分片 OCR，辅助序列按单帧 OCR。
5. [消息融合](utils/chat_message_fusion.py#L408) 保留主序列正文和顺序。辅助帧按发送者与规范化正文匹配，仅补时间。重复消息匹配存在歧义时不强行分配，冲突时保留主时间及候选值。**只在辅助帧出现的正文不会进入最终对话**，这是当前明确的策略。

### 输出字段的使用边界

| 字段 | 当前含义 |
| --- | --- |
| `conversation` / `observations` | 最终主序列消息 / 主长图与辅助帧的 OCR 记录。阶段汇总文件对应字段为 `messages` / `frames` |
| `timestamp_seconds` / `timestamp` | 画面在视频中的秒数 / 从聊天界面时间分隔符推导的发送时间，两者不能互换 |
| `time_status` | `RECOGNIZED`、`INHERITED`、`UNKNOWN`、`CONFLICT`。首条消息关联可见时间，后续消息可能继承同一时间。不能据此确定每条消息的精确发送秒数 |
| `quality.ocr_frames` | 主长图数量加辅助单帧数量，不等于源视频帧数或实际 OCR 推理次数 |
| `quality.classifier_frames` | 由总帧数估算的最大采样数。分类提前命中或读取失败时会高于实际检测数 |
| `processing.status` | 主路径返回 `COMPLETED` 或 `SKIPPED`。异常向上抛出并尝试写入失败清单。清单中的 completed 也可能对应业务跳过 |

## 主要发现与修复建议

### 优先处理

1. **图片接口的密钥校验恒为真。** [validate_key 第 18–22 行](business/paddleocr_bussiness_main.py#L18) 在读取配置和比较密钥前直接返回 True。[路由](router.py#L31) 仍限制来源 IP 并检查 Bearer 格式，但允许来源的请求没有经过有效密钥比对。移除提前返回，缺少密钥配置或令牌为空时拒绝请求，保留常量时间比较。
2. **服务默认记录整份 OCR 结果。** [recognize_image 第 43–46 行](business/paddleocr_bussiness_main.py#L43) 在普通 INFO 日志中输出全部识别文字和坐标，可能包含私密对话。建议只保留行数、尺寸、耗时和请求标识。另见 [阶段文件管理](utils/run_artifacts.py#L15)，关闭调试仍会保存帧、长图和消息汇总，应明确访问范围及保留期限。
3. **视频补采可能打乱拼接顺序。** [局部解码](utils/video_ffmpeg.py#L204) 每次从零计数，[补采帧](utils/video_ffmpeg.py#L432) 沿用局部编号，[写文件](utils/video_ffmpeg.py#L361) 时与全片采样编号混用。抽帧汇总虽按时间排好，后续重新扫描目录时却按 [帧号优先](utils/frame_sort.py#L34) 排序。例如第 12 秒的局部第 3 帧会排到第 5 秒的全片第 50 帧之前。建议用统一提交序号标识帧，以视频时间和提交序号排序，保留原局部编号供追溯。
4. **解码异常可能被标为完成。** [FFmpeg 管道](utils/video_ffmpeg.py#L159) 对非零退出码仅记录警告。若输出提前结束且未触发帧格式异常，后续可能继续处理空帧或残缺帧。[筛帧函数](utils/filter_chat_keyframes.py#L112) 允许返回空列表，[结果组装](business/video_business.py#L343) 仍标记完成。应区分主动停止补采与解码失败，传播真实错误，并分别报告无有效帧和无可识别文字。

### 影响对话准确性与接口一致性

5. **长图正文可能被二次裁剪。** [拼接阶段](utils/merge_long_image.py#L559) 已去掉顶部和底部栏，[解析阶段](utils/ocr_long_chat.py#L1135) 又按完整截图假定标题栏、输入栏存在，并从顶部居中文字中[选择联系人](utils/ocr_long_chat.py#L1240)。可能漏掉首尾消息，或把正文误认成对方名称。未知发送者又会被[时间匹配逻辑](utils/chat_message_fusion.py#L241)排除。建议显式传递是否已裁剪，联系人信息从完整原帧获取。
6. **平台字段不一致。** [命令行](main.py#L17) 允许四个平台，但 [平台覆盖](business/video_business.py#L49) 仅在自动分类已判定 CHAT 后生效。指定 TELEGRAM 或 GENERIC 无法强制处理未命中的视频。[OCR 来源](utils/ocr_long_chat.py#L1178) 固定写入 wechat，QQ 结果也会出现错误来源。应分离自动检测结果与指定配置，将实际平台传给解析器，并明确支持范围。
7. **历史录屏随处理日期变化，原始时间也可能丢失。** [校正器](utils/message_time_correction.py#L65) 对“昨天”、纯时分及缺年份日期默认使用系统当天，主入口未传录制日期。[初次解析](utils/ocr_long_chat.py#L852) 生成 timestamp，融合时[显式设置缺失的 timestamp_raw](utils/chat_message_fusion.py#L100) 为 None，导致[后续回退](utils/message_time_correction.py#L209)无法取到初次时间。建议全链路传入同一可信参考日期，保留原始分隔文本和首次解析值，缺少可靠日期时标注推断依据。
8. **大图坐标与原图不一致。** [图片加载](utils/paddleocr_main.py#L80) 将最长边超过 2400 像素的图缩小，接口直接返回缩小图的识别坐标。以 4000 像素长边为例，坐标约为原图的 60%。建议按实际宽高比例映射回原图，并在响应契约中明确坐标系。

### 部署与维护

- [配置加载](utils/config.py#L6) 直接导入 yaml，[依赖清单](requirements.txt) 未显式声明 PyYAML。主采样需要系统可执行文件 ffmpeg，ffprobe 探测失败时有默认帧率回退。当前环境是否具备这些依赖未经运行验证。
- [上传处理](router.py#L57) 一次读入全部文件，应用内未见上传字节数或解码像素数限制。建议分块写入并限制输入规模，避免并发大图挤占内存。
- [长图输出](utils/merge_long_image.py#L725) 对超过 65,500 像素高的单段直接抛错。建议在达到阈值前分段，并延续原帧映射。
- [旧实验分支](business/video_business.py#L364) 引用了当前源码树未见的 utilsBk 模块，[比较逻辑](business/video_business.py#L539) 引用了未见的 utils.text_matching。两者均为函数内导入，未进入当前 CLI 主路径。修改视频主流程时应以 business/video_business.py 为准，另有 business/video_run.py 独立实现。

## 验证范围

静态查看了 [消息匹配测试](test_message_fusion_matching.py) 和 [时间校正测试](test_message_time_correction.py) 的覆盖场景，包含重复内容、时间冲突、截图切换和继承规则。未执行这些测试。报告不提供识别准确率、吞吐量、实际部署状态或构建通过结论。
