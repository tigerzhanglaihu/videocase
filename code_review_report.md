# video_ocr 代码逻辑检查报告（2026-11-18 复核版）

检查范围：项目根目录下全部 20 个 Python 文件、`config/video_profiles.json`、`README.md`（不含 `artifacts/` 内图片）。
检查方式：静态通读 + 模块交叉引用核对 + 历史运行产物（`manifest.json`）佐证。本机 `python` 只是 Microsoft Store 占位符（执行返回 9009），无可用解释器，**未运行代码**。

> 相对上一版报告：`utils/align.py`（424 行）为新增的帧级对齐引擎，`message_associator.py`、`conversation_ordering.py`、`conversation_reconstructor.py` 均已改写以接入它；`aligner.py` 已无调用方。上一版的「位移未按帧间隔缩放」问题已确认修复，同时新增 1 项 P1 与 2 项 P2，详见第五节。

---

## 一、总体结论

- 分层依旧清晰：CLI（`main.py`）→ 业务编排（`business/`）→ 原子能力（`utils/`）。
- 新引入的 `align.py` 把「相邻帧位移估计」升级为「全序列全局 Y 坐标对齐」：文本精确/模糊匹配 + 位移簇共识 + 一对一约束 + 跨帧桥接 + 外推标记，并输出 `coverage` 自检结果。方向正确，比原来的单步 `aligner.py` 稳健得多。
- 历史产物显示 **8 次运行全部 `completed`**，均为 `CHAT / GENERIC / 0.9991 / 198 帧`；最新一次（`20261118_213903_193862_d31439c2`）就是本轮修复后的端到端验证，消息数 346、时间冲突 0。
- 剩余主要风险：**外推误差可被后续帧"洗白"为已知位置**（P1-3）。上一版的 P0-1（气泡外文本丢弃）与 P0-2（跨午夜错序）已在本轮修复，见第五节「修复记录」。
- 工程债：4 个未被引用的模块（其中 `aligner.py` 与 `align.py` 是两套并存的位移引擎）、Profile 字段继续空转、`min_confidence` 语义未改。

---

## 二、模块职责

| 位置 | 职责 | 状态 |
| --- | --- | --- |
| `main.py` | argparse CLI，调用 `process_video`，输出 JSON 到 stdout 或 `-o` 文件 | 使用中 |
| `test_video.py` | 集成冒烟脚本，打印环境版本 + 结果摘要 | 使用中（非单测） |
| `business/video_business.py` | 编排：校验 → 元信息 → 分类 → 分流 → 采样识别 → 重建 → 落盘日志 | 使用中 |
| `utils/extractor.py` | 视频元信息、40/50/60% 预检帧、按 `sample_fps` 采样 | 使用中 |
| `utils/classifier.py` | 三帧 OCR 判定 CHAT 闸门；可选视觉分类器注册 | 使用中 |
| `utils/chat_recognition.py` | 气泡检测、整帧 OCR、文本归组、左右归属、时间分隔符识别 | 使用中（核心） |
| `utils/message_time.py` | 可见时间文本解析、日期分隔符判定 | 使用中 |
| `utils/ui_filter.py` | 剔除固定顶部状态栏时钟（仅重建副本） | 使用中 |
| `utils/align.py` | **新增**：整段帧序列的全局 Y 对齐（匹配 + 共识 + 桥接 + 外推 + 覆盖率自检），含 JSONL CLI | 使用中（核心） |
| `utils/message_associator.py` | 调用 `align_chat_observations`，跨帧关联消息成 track，维护分段与未解析边界 | 使用中（已改写） |
| `utils/conversation_ordering.py` | 消息时间 → 同帧邻居锚点 → 段内全局 Y → 帧序兜底 | 使用中（已改写） |
| `utils/conversation_reconstructor.py` | 重建编排，输出 canonical conversation + 诊断 | 使用中（已改写） |
| `utils/text_matching.py` | 文本归一化、相似度、选最完整文本 | 使用中 |
| `utils/run_artifacts.py` | 每次运行的 keyframe 目录与 `manifest.json` | 使用中 |
| `utils/config.py` | 读取 `config/video_profiles.json` | 使用中 |
| `utils/aligner.py` | 旧的相邻帧位移估计，项目内已无任何 import | **未被引用（已被 align.py 取代）** |
| `utils/merger.py` | 旧接口 façade：`merge_observations` | **未被引用** |
| `utils/ocr.py` | 另一套 PaddleOCR 适配器 `run_ocr` | **未被引用** |
| `utils/visual_matcher.py` | 位移估计占位实现，恒返回 `None` | **未被引用** |

---

## 三、主流程与数据流

```
main.py
  └─ process_video()
       ├─ _validate_input()                  扩展名 .mp4/.mov
       ├─ KeyframeRunLog()                   artifacts/keyframes/<视频名>/<run_id>/
       ├─ inspect_video()                    fps / 帧数 / 宽高 / 时长
       ├─ _classify()
       │    ├─ 手动 --type  → 直接构造 Classification（置信度 1.0）
       │    └─ 自动        → extract_classifier_frames() 抽 3 帧
       │                     → save_frame("classifier")
       │                     → classify_video_frames() 逐帧 OCR，任一帧有消息即 CHAT
       └─ 分流
            ├─ CHAT            → _process_chat()
            ├─ DOCUMENT / WEB  → SKIPPED（专用流程未实现）
            └─ OTHER / UNKNOWN → SKIPPED
       └─ run_log.finish()  + 返回 keyframe_log / keyframe_manifest
```

`_process_chat` 内部（[video_business.py](file:///f:/video_ocr/business/video_business.py#L137-L188)）：

```
load_profile(platform) → sample_fps（其余字段仍未使用）
iter_sampled_frames(..., cached_frames)   预检帧直接复用图像，其余按 stride 读取
  → save_frame("analysis")
  → 已有预检观测则只补 timestamp；否则 recognize_chat_frame()
  → 按 frame_index 排序
  → reconstruct_with_details()
       ├─ filter_fixed_ui_observations()      deepcopy 后剔除顶部固定时钟
       ├─ associate_messages()
       │    ├─ align_chat_observations()       全序列全局 Y 对齐（align.py）
       │    ├─ 逐帧计算 position_known / segment / 未解析边界
       │    └─ 贪心一对一匹配成 track
       ├─ _canonical_message()                选最佳文本、聚合时间、位置与分段
       └─ order_tracks()                      消息时间 → 同帧锚点 → 段内全局 Y → 帧序
  → conversation（同时以同一对象写入兼容字段 messages）
```

---

## 四、核心算法逐环节分析

### 1. 分类门禁（`classifier.py`）
- 三帧任一帧 `messages` 非空即判定 CHAT（[classifier.py](file:///f:/video_ocr/utils/classifier.py#L40-L58)）。
- 置信度取该帧所有消息置信度的最大值；`min_confidence` 只作用于可选的视觉模型，不参与 OCR 闸门。
- 未注册视觉模型且三帧都无气泡消息 → `UNKNOWN` 并直接跳过全视频采样，因此「气泡漏检」会升级成「整段视频被判非聊天」。

### 2. 预检帧抽取（`extractor.py`）
- 在 40/50/60% 位置 `seek`，围绕目标帧先向后、再向前各搜索最多 1 秒，跳过灰度均值 < 3.0 的黑帧（[extractor.py](file:///f:/video_ocr/utils/extractor.py#L34-L70)）。
- 目标索引重复时直接 `continue`，不重新选点，因此可能少于 3 帧。

### 3. 全视频采样（`extractor.py`）
- `stride = round(fps / sample_fps)`，默认 10fps；非采样帧用 `grab()` 跳过。
- 预检帧无论是否落在 stride 上都产出，且复用缓存图像，避免重复解码（[extractor.py](file:///f:/video_ocr/utils/extractor.py#L83-L100)）。

### 4. 单帧识别（`chat_recognition.py`）
- 双颜色掩膜（绿 / 近白）+ 闭开运算 + 轮廓几何过滤得到气泡框；白泡允许居中，绿泡排除居中。
- `self_side` 由绿泡左右分布投票得出；`speaker_role` 由「是否与 self_side 同侧」推导。
- OCR 行只有与气泡框重叠 ≥ 行框面积 45% 才归入消息；未被气泡占用的行中，命中时间格式且不在顶部 7% 的进入 `date_separators`，命中系统提示正则的进入 `system` 消息，**其余全部丢弃**（[chat_recognition.py](file:///f:/video_ocr/utils/chat_recognition.py#L111-L140)）。
- 时间分隔符只赋给其**下方最近一条**消息，日期上下文向下传播（[chat_recognition.py](file:///f:/video_ocr/utils/chat_recognition.py#L181-L199)）。

### 5. 全局对齐 + 跨帧关联（`align.py` + `message_associator.py`）
- `align_chat_observations` 把每帧的消息框适配成 `[x0,y0,x1,y1]` 行，调用 `align_frames`（[align.py](file:///f:/video_ocr/utils/align.py#L329-L385)）。
- 相邻帧匹配分两级（[align.py](file:///f:/video_ocr/utils/align.py#L86-L121)）：
  - 精确：文本归一化后全等，`|Δx| ≤ 30`、`|Δw| ≤ 30`；
  - 模糊：`|Δx| ≤ 45`、宽度差 ≤ max(60, 18%)、长度差 ≤ 5、相似度 ≥ 0.55。
- `_best_consensus` 在 ±12px 容差内为每个候选中位数位移投票，先做一对一分配再计票，最后取「匹配数最多、得分最好、离散最小」的簇，要求支持数 ≥ 2（[align.py](file:///f:/video_ocr/utils/align.py#L123-L160)）。
- 物理约束：单步位移不得超过 `view_height - 70`，且弱支持（<5）的反向位移会被惯性否决（[align.py](file:///f:/video_ocr/utils/align.py#L227-L245)）。
- 单步失败后，尝试与 i-2…i-4 帧做「桥接匹配」，支持数要求更高（[align.py](file:///f:/video_ocr/utils/align.py#L247-L271)）。
- 桥接也失败时，用上一次位移外推并标记 `extrapolated` / `unresolved`，同时累加 `uncertainty_px`（[align.py](file:///f:/video_ocr/utils/align.py#L273-L280)）。
- 输出 `coverage`：最大步长、越界帧列表、`verified`（无越界且无外推帧即视为通过）。
- 关联层把累积 `offset` 差作为跨 gap 的真实位移（[message_associator.py](file:///f:/video_ocr/utils/message_associator.py#L125-L142)），因此**上一版报告中的「位移未按 gap 缩放」已修复**。
- 匹配条件：同角色同侧、文本兼容（包含关系 ≥40% 或相似度 ≥0.82）、横向中心与宽度受限、Y 误差在容差内；`gap > 12` 帧不再续接；同一帧内 track 与消息一对一（[message_associator.py](file:///f:/video_ocr/utils/message_associator.py#L16-L52)）。

### 6. 重建与排序（`conversation_reconstructor.py` + `conversation_ordering.py`）
- 每个 track 聚合出 `text / confidence / source_frames / first_seen / last_seen / message_time / time_status / global_y / position_segment / source_observations` 等溯源字段。
- 同一 track 出现多个「日期上下文 + 分钟数」组合 → `CONFLICT`；无时间证据 → `UNKNOWN`（[conversation_reconstructor.py](file:///f:/video_ocr/utils/conversation_reconstructor.py#L132-L141)）。
- 排序（[conversation_ordering.py](file:///f:/video_ocr/utils/conversation_ordering.py#L34-L94)）：
  1. 已识别时间 → `(0, minute_of_day)`；
  2. 无时间但能从同帧已知时间邻居推出插入点 → `(0, 锚点中位数)`，跨度 >120 分钟则放弃；
  3. 同一位置分段内 → `(1, 段首见时间, global_y, first_seen)`；
  4. 其余 → `(1, first_seen, 1, 0)`，并写入 `order_basis` / 诊断原因。
- 明确声明视频时间不作为发送时间（`video_timestamp_is_send_time: false`）。

### 7. 产物与可观测性（`run_artifacts.py`）
- 目录名含微秒时间戳 + uuid，`exist_ok=False`，天然防冲突。
- 同一 `frame_index` 只写一张图，`categories` 记录 `classifier` / `analysis` 用途。
- 失败路径也写 `manifest.json`（`status=failed` + `error_type`），保留已保存的关键帧。
- 重建诊断写入 `result.reconstruction`（阶段、消息数、时间统计、分段数、对齐覆盖率、冲突数）。

---

## 五、问题清单

### P0（本轮已修复）

**修复记录 1：气泡外 OCR 文本被整帧丢弃**

- `recognize_chat_frame` 不再在无气泡时提前返回，而是继续 OCR（[chat_recognition.py](file:///f:/video_ocr/utils/chat_recognition.py#L199-L201)）。
- 未归属气泡的行先分离日期分隔符与系统提示，其余内容区行（高度 10%–88%、宽度 < 80%、非居中）按「同侧 + 同左边缘 + 行距紧凑」合并为文本块（[chat_recognition.py](file:///f:/video_ocr/utils/chat_recognition.py#L111-L190)）。
- 仅当左右两侧同时出现时才产出 `source=text_fallback` 消息，并与气泡框重叠 ≥50% 的块去重，避免文档截图与单侧 UI 文案误开聊天闸门（[chat_recognition.py](file:///f:/video_ocr/utils/chat_recognition.py#L263-L276)）。

**修复记录 2：跨午夜排序错序**

- 新增 `parse_day_offset` 识别 今天/昨天/前天；`_resolve_day_offsets` 在每个位置分段内按 `global_y` 顺序扫描，回退超过 720 分钟即判定跨午夜并进位一天（[message_time.py](file:///f:/video_ocr/utils/message_time.py#L17-L35)、[conversation_ordering.py](file:///f:/video_ocr/utils/conversation_ordering.py#L10-L75)）。
- 排序键从 `minute_of_day` 改为「绝对分钟 = 天数 × 1440 + 分钟」，同帧锚点也随之使用绝对分钟，23:58 → 00:01 不再被倒置。
- 时间冲突判定改为只按分钟数比较，避免同一消息因日期分隔符时隐时现而被误判 `CONFLICT`（[conversation_reconstructor.py](file:///f:/video_ocr/utils/conversation_reconstructor.py#L109-L121)）。

以下为原始问题描述，保留作为回归背景。

**1. 消息识别强依赖气泡检测，落在气泡外的 OCR 文本被整体丢弃**
修复前：只有与气泡重叠的 OCR 行才会成为消息，且无气泡框的帧直接返回空观测。后果：
- 深色模式、自定义皮肤、图片气泡、长文本换行导致掩膜断裂时，整帧无消息；
- 三帧预检均为空 → 判 `UNKNOWN` 并**跳过全视频采样**，用户会误以为「不是聊天视频」；
- 即使 `--type CHAT` 强制进入，无消息的帧也无法参与对齐（`align.py` 只对齐消息框），会加剧下一节的误差累积。

**2. 排序只使用「分钟数」，忽略日期上下文，跨午夜会错序**
修复前：所有 `RECOGNIZED` 时间折算为 `minute_of_day` 后直接比较，`date_context` 只用于识别 `CONFLICT`，不参与排序。23:58 → 00:01 时后一条会被排到最前，「昨天 / 今天」共存时同理。

### P1：稳定性与正确性风险

**3. 外推误差会沿状态链被「洗白」为已知位置**
外推帧被标记为 `extrapolated`（[align.py](file:///f:/video_ocr/utils/align.py#L273-L280)），但只要下一帧能匹配成功，该帧就以 `exact` 状态出现（[align.py](file:///f:/video_ocr/utils/align.py#L234-L245)），且 `uncertainty` 会折半；桥接同样只校验匹配支持数，不检查锚点帧 j 自身是否为外推帧（[align.py](file:///f:/video_ocr/utils/align.py#L247-L271)）。`align_chat_observations` 仅按状态名判定 `position_known`（[align.py](file:///f:/video_ocr/utils/align.py#L368-L375)），`coverage.verified` 也只看「是否出现外推状态」和步长上限（[align.py](file:///f:/video_ocr/utils/align.py#L295-L318)）。因此：
- 一次外推误差（可达成百像素）会永久留在累积 `offset` 中，后续所有帧都被视为「位置已知」；
- `coverage.verified` 可能为 `True`，给出虚假的确定性信号；
- 受影响的消息在段内按错误的全局 Y 排序，且 `_canonical_message` 会据此产出 `global_y` 与 `position_segment`（[conversation_reconstructor.py](file:///f:/video_ocr/utils/conversation_reconstructor.py#L122-L129)、L164-L169）。
建议：让「未知」沿链传播（若 i-1 非 `position_known`，则 i 也不得标为已知，或至少不清零 `uncertainty`），桥接前检查 `states[j]`，并把 `uncertainty_px` 纳入 `position_known` 判定。

**4. 4 个模块从未被引用，其中 `aligner.py` 是与 `align.py` 并存的第二套位移引擎**
`utils/aligner.py`、`utils/merger.py`、`utils/ocr.py`、`utils/visual_matcher.py` 均无任何调用方（`merger.py` 仅自己 import `reconstruct_conversation`）。风险：
- `aligner.py` 的 `estimate_vertical_displacement` 与新链路语义相近但实现不同（[aligner.py](file:///f:/video_ocr/utils/aligner.py#L14-L59)），容易被误认为现行算法；
- `ocr.py` 会再创建一个 PaddleOCR 实例，且输出 `bbox = [x1, y1, x2, y2]`，与项目约定的 `[x, y, w, h]` 相反（[ocr.py](file:///f:/video_ocr/utils/ocr.py#L26-L33)）；
- `visual_matcher.py` 是恒返回 `None` 的占位实现。
建议：直接删除这 4 个文件；若保留需在 README 标注「预留」并统一 bbox 约定。

**5. Profile 配置字段继续空转**
`config/video_profiles.json` 中 `content_region`、`fixed_top_region`、`fixed_bottom_region`、`bubble_colors`、`alignment` 全部为 `null`/默认值，代码只消费 `sample_fps`（[video_business.py](file:///f:/video_ocr/business/video_business.py#L149-L156)）。新对齐引擎的参数在调用侧硬编码（`min_support=2, bridge_max_frames=4`，[message_associator.py](file:///f:/video_ocr/utils/message_associator.py#L60)），仍未从 Profile 注入。
后果：改配置无法调优，平台差异只体现在名字上。
建议：把 `alignment.{min_support,bridge_max_frames}` 等真正透传；否则删除这些字段。

**6. `min_confidence` 命名与实际语义不符**
[classifier.py](file:///f:/video_ocr/utils/classifier.py#L31) 的 `min_confidence=0.75` 只用于视觉模型（L51、L71）；OCR 闸门无论置信度多低都放行，返回的 `confidence` 只是「最大单条消息置信度」。下游若按该值做阈值判断，会与门禁结论不一致。
建议：改名为 `vision_min_confidence`，或在 OCR 路径显式应用阈值并在 `reason` 中说明。

### P2：一致性、性能与可维护性

**7. `messages` 与 `conversation` 指向同一个列表，输出体积翻倍**
[video_business.py](file:///f:/video_ocr/business/video_business.py#L172-L174) 直接 `result["messages"] = conversation`，CLI 序列化时 `conversation` 与 `messages` 各写一遍；[test_video.py](file:///f:/video_ocr/test_video.py#L49-L51) 的摘要也同时输出两者。198 帧样例的对话 JSON 接近翻倍。
建议：保留字段但只在需要兼容时输出，或改为同一引用的浅层序列化/提供 `--legacy` 开关。

**8. `global_y` 的坐标基准不一致（中心 vs 顶边）**
逐条观测的 `global_y` 用消息框**中心**减 offset（[align.py](file:///f:/video_ocr/utils/align.py#L282-L293)），而 canonical 消息的 `global_y` 用 bbox **顶边**减 offset（[conversation_reconstructor.py](file:///f:/video_ocr/utils/conversation_reconstructor.py#L122-L129)），`screen_y` 也是顶边。同一字段两种基准，下游混用时会有半个气泡高度的系统偏差。
建议：统一为顶边或中心，并在字段名中体现（如 `global_center_y`）。

**9. 顶部固定 UI 的判定阈值不一致**
`ui_filter` 用 `height * 0.06`（[ui_filter.py](file:///f:/video_ocr/utils/ui_filter.py#L28-L33)），`message_time.is_date_separator` 用 `height * 0.07`（[message_time.py](file:///f:/video_ocr/utils/message_time.py#L55-L59)）。6%–7% 这一带的状态栏时钟既不被当作分隔符，也不被固定 UI 过滤（实际因不归属气泡被丢弃，暂未出错，但规则分裂）。

**10. `process_video` 的 `output_path` 参数完全未使用**
[video_business.py](file:///f:/video_ocr/business/video_business.py#L16-L27) 接收该参数，但函数体内无引用；实际写文件由 [main.py](file:///f:/video_ocr/main.py#L22-L31) 完成。公共 API 容易误导调用方。

**11. 分类帧可能不足 3 张且不补位**
目标索引重复时直接跳过（[extractor.py](file:///f:/video_ocr/utils/extractor.py#L44-L47)），对超短视频或异常元数据会降低闸门可靠性；建议重复时在同比例附近重新选点。

**12. 关键帧产物无保留策略**
每次运行固定落盘约 198 张 JPEG，`artifacts/` 已累积 7 次运行（约 1386 张），只有创建没有清理或上限。建议增加保留条数/天数或 `--keep-frames` 开关。

**13. 关联与排序的残余边界**
- `gap > 12` 帧直接放弃续接（[message_associator.py](file:///f:/video_ocr/utils/message_associator.py#L125-L127)）；10fps 下约 1.2 秒，极快滚动仍会断轨；
- 位移不可用时退化为全局 Y 比较，容差上限 240px（[message_associator.py](file:///f:/video_ocr/utils/message_associator.py#L34-L45)），可能把相邻消息连成一条 track；
- 无法锚定的 `UNKNOWN` 消息统一排在所有「已识别时间」消息之后（group 0/1，[conversation_ordering.py](file:///f:/video_ocr/utils/conversation_ordering.py#L34-L88)），跨分段时只按「段首见时间」整段后移。

**14. 文本处理存在三份实现，另有少量冗余代码**
`aligner._normalize`、`align._text_similarity`、`text_matching.normalize_text/text_similarity` 各自维护；`align.py` 顶部 `import math` 未使用；`_canonical_message` 计算的 `order_confidence`（[conversation_reconstructor.py](file:///f:/video_ocr/utils/conversation_reconstructor.py#L161-L162)）随后被 `order_tracks` 覆盖。

**15. 时长按 `frame_count / fps` 估算**
[extractor.py](file:///f:/video_ocr/utils/extractor.py#L17-L25) 对定帧率视频准确，对 VFR（部分手机录屏 / MOV）有偏差；`fps <= 0` 直接抛错，缺少按时间戳探测的降级路径。

---

## 六、本次复核确认的修复

- **位移按 gap 缩放（上一版 P1-3）：已修复。** 现在 `align.py` 输出的是累积 `offset`，关联层用 `offsets[current] - offsets[last_seen]` 作为跨 gap 的真实位移（[message_associator.py](file:///f:/video_ocr/utils/message_associator.py#L128-L142)），不再用单步位移外推到多帧。
- **关联的空间约束更保守**：位移不可用时改用全局 Y + 不确定度容差，而不是屏幕 Y；跨不确定边界时显式新建位置分段并记录 `unresolved`（[message_associator.py](file:///f:/video_ocr/utils/message_associator.py#L84-L101)）。
- **排序新增段内全局 Y 依据**：同一对齐分段内，无时间消息可按内容位置排序，而不是只能靠视频帧序（[conversation_ordering.py](file:///f:/video_ocr/utils/conversation_ordering.py#L70-L86)）。
- **对齐自检产物**：`coverage`（最大步长/越界帧/verified）与 `reconstruction` 诊断一起回传，便于排查断轨。

---

## 七、值得保留的设计

- **闸门 + 缓存复用**：预检帧在分析阶段直接复用图像与 OCR 结果，避免重复计算与重复解码。
- **不虚构发送时间**：时间冲突标 `CONFLICT`、无证据标 `UNKNOWN`，视频时间明确不作为发送时间。
- **一对一约束**：对齐投票与消息关联都在「一对一分配」之后计分，重复文本（如多条「好的」）不会靠 N×M 候选虚增支持数。
- **原始观测不可变**：固定 UI 过滤对 `observations` 做 `deepcopy` 后改写，原数据保留完整溯源。
- **确定性输出**：帧、track、消息、候选匹配均有显式排序，便于 diff 与回归。
- **失败可追溯**：异常路径也写 `manifest.json`（状态 + 错误类型），保留已保存的关键帧。

---

## 八、建议修复顺序

1. ~~为 OCR 文本行增加气泡缺失时的兜底分组（P0-1）~~（已完成）
2. ~~排序键引入日期上下文（P0-2）~~（已完成）
3. 修复外推误差沿链传播的问题（P1-3）：桥接前检查锚点状态，非已知帧不得产出 `position_known`。
4. 删除 4 个孤儿模块，尤其 `aligner.py`（P1-4），避免两套位移引擎并存。
5. 打通 Profile 的 `alignment` 等字段，或从配置中删除（P1-5）。
6. 重命名 `min_confidence`（P1-6），统一 6%/7% 阈值（P2-9）。
7. 收敛 `messages` 重复输出（P2-7）与 `global_y` 基准（P2-8）。
8. 增加关键帧清理策略（P2-12）与少量单元测试（时间解析、相似度、跨天排序、外推传播）。

---

## 九、检查限制

- 未执行任何 Python 代码：`python` 仅为 Microsoft Store 占位符（exit 9009），`conda` 不在 PATH；结论来自静态阅读与历史产物。
- 历史产物证据：`artifacts/keyframes/1a9d9ac108c782ffaaab5ba928e4039f/` 下 7 次运行均为 `completed`、`CHAT / GENERIC / 0.9991`、198 帧；最近 3 次（2026-11-18 21:05 / 21:19 / 21:25）发生在新对齐链路接入后，说明样例视频可跑通，但不能覆盖上述边界场景。
- 未评审 `artifacts/` 内图片内容与 `1a9d...mp4` 素材本身；未做性能实测。
