# video_ocr 代码 Review 报告（自 `business/video_business.py` 起）

- 评审对象：`business/video_business.py` 及其下游调用链
- 评审方式：静态代码走读（逐函数追踪调用链、数据流转与边界条件）
- 评审日期：2026-12-25
- 说明：本报告未重新执行完整 MP4 端到端流程，涉及"实际运行效果"的判断均标注为静态推断；建议按文末优先级逐项复现验证。

---

## 一、总体调用链

```text
main.py:main()
└─ business/video_business.py: process_video()                      [L37-85]
   ├─ KeyframeRunLog(path)                                          utils/run_artifacts.py
   ├─ inspect_video(path)                                           utils/extractor.py:15
   ├─ classify_video(path, debug)                                   business/classifier_frames.py:122
   │   └─ detect_chat_video()  ── 20%/50%/80% 采样 3 帧，命中即停
   │       └─ detect_chat_app() + calculate_chat_ui_bounds()        utils/chat_screenshot_detector.py / utils/updown_check.py
   ├─ _new_result()                                                 [L354-373]
   ├─ _generate_chat_frame_artifacts()                              [L87-336]
   │   ├─ load_profile(platform)                                    utils/config.py:15
   │   ├─ extract_coherent_keyframes_ffmpeg()                       utils/video_ffmpeg.py:316
   │   ├─ observe_chat_frame_visual / is_chat_observation           utils/filter_chat_keyframes.py:779 / 931
   │   ├─ crop_chat_frames()                                        utils/updown_check.py:18
   │   ├─ is_blurry()                                               utils/filter_chat_keyframes.py:958
   │   ├─ filter_similar_images()                                   utils/image_dedup.py:17
   │   ├─ filter_chat_keyframes_bidirectional(up/down)              utils/filter_chat_keyframes.py:65
   │   ├─ plan_chat_stitching() ×2                                  utils/merge_long_image.py:510
   │   ├─ merge_chat_images(type="auto")                            utils/merge_long_image.py:564
   │   ├─ ocr_long_pic()                                            utils/ocr_long_chat.py:957
   │   ├─ ocr_frame()                                               utils/ocr_frame.py:16
   │   └─ ChatJsonMerger().merge()                                  utils/merge_chat_json.py:343
   └─ _apply_chat_result()                                          [L376-382]
```

数据流核心事实：

| 阶段 | 产物 | 坐标/时间语义 |
| --- | --- | --- |
| `frames/` | ffmpeg 采样并筛选后的关键帧 PNG | `frame_{采样序号}_{视频秒数}s.png` |
| `frames_valid/` | 视觉判定为聊天的原帧 | 原帧尺寸 |
| `frames_cropped/` | 统一裁剪正文 | 尺寸 = 原帧高 - 上下栏 |
| `frames_deduplicated/` | pHash 去重后 | 同上 |
| `keyframes_forward/`、`keyframes_reverse/` | 上滑/下滑两路关键帧 | 同上（已裁正文） |
| `long_images/merged_long_XXX.jpg` | `type="auto"` 拼接长图 | 长图坐标；`source_mappings` 记录 `y_start/y_end`（长图坐标）与 `source_y_start/source_y_end`（原帧坐标） |
| `primary_ocr` | 每张长图的 OCR 结果 | 消息 `position` 为长图坐标；按 `y_start<=center_y<y_end` 回填来源帧 |
| `frame_ocr` | 每个唯一关键帧的 OCR 结果 | `ocr_frame(crop_bounds=bounds)` 把 `position` 还原为原帧坐标 |
| `conversation` | `ChatJsonMerger.merge()` 输出 | 长图定主线，关键帧只补时间、按规则插入缺失消息 |

---

## 二、`video_business.py` 逐段逻辑

### 1. `process_video()` [L37-85]

1. `_validate_input`：仅允许 `.mp4` / `.mov`（L346-351）。
2. 创建 `KeyframeRunLog`：每次运行在 `artifacts/keyframes/<视频名>/<run_id>/` 下预建 9 个阶段目录。
3. `inspect_video` + `classify_video`：
   - `classify_video` 调用 `detect_chat_video`，在 20%/50%/80% 三处各取 1 帧；命中 `wechat`/`qq` 即停；命中帧上调用 `calculate_chat_ui_bounds(frame, with_recipient=True)` 得到 `chat_top_ratio`、`chat_bottom_margin_ratio`、`recipient`。
4. 若 `classification.type == "CHAT"` 且入参给了 `platform`，覆盖 `classification.platform`（校验 `_PLATFORMS`）。
5. `CHAT` 进入 `_generate_chat_frame_artifacts`；否则 `processing.status="SKIPPED"`。
6. 结束写 manifest；异常时 `run_log.finish("failed", ...)` 后重抛。

### 2. `_generate_chat_frame_artifacts()` [L87-336]

按顺序：

| 步骤 | 代码 | 说明 |
| --- | --- | --- |
| 配置 | L98-101 | `sample_fps` 来自 `config/video_profiles.yaml`，四种平台当前都是 10 |
| 抽帧 | L103-109 | ffmpeg `fps=` 滤镜 + `showinfo`，按位移一致性挑选关键帧，支持回退补采；`processed_frames` 为采样帧数 |
| 有效帧 | L111-123 | 逐帧 `observe_chat_frame_visual`，按 `top_valid && bottom_valid && bubbles_valid` 复制到 `frames_valid/` |
| 统一裁剪 | L125-128 | `crop_chat_frames` 用分类阶段的 `margin_ratios` 计算 `bounds`（原帧像素），所有帧必须同尺寸，否则抛错 |
| 标题兜底 | L131-133 | `recipient` 为空时对参考帧再跑一次 `calculate_chat_ui_bounds(..., with_recipient=True)`（触发一次 OCR） |
| 模糊过滤 | L135-140 | 对裁剪后的图做 Laplacian 方差判断，阈值 5000 |
| 相似去重 | L141-148 | pHash 只与上一张保留图比较，阈值 0.95，被排除的模糊帧不参与基线 |
| 双路关键帧 | L149-160 | `scroll_type="up"`（跟底部气泡）与 `"down"`（跟顶部气泡）；返回按视频时间排序的帧列表并复制到各自目录 |
| 拼接方案 | L162-164 | `plan_chat_stitching` 算 `coverage`、`success_rate`、相邻对 `links`；反向扫描 `reuse=forward_plan` |
| 方向选择 | L166-173 | 比较 `(plan.rank, 帧数)`，大者为主方向（primary），另一路为次方向（secondary）；同分倾向 reverse |
| 元数据 | L174-184 | `primary_meta`/`secondary_meta` 含 `sequence_role`、`scan_direction`、`direction` |
| 长图拼接 | L186-228 | 仅在有 `primary_frames` 时执行；`merge_chat_images(path=primary_frames[0].parent, type="auto", plan=primary_plan, source_y_offset=bounds["top_y"])`；`direction=="up"` 时反转分段顺序 |
| 长图 OCR | L229-250 | `ocr_long_pic` 识别每张长图；按消息中心 `y` 命中 `source_mappings` 区间回填 `source_file/frame_index/timestamp_seconds` 与 `primary_meta` |
| 单帧 OCR | L252-287 | 正反向关键帧按文件名合并去重后，对每一张调用 `ocr_frame(crop_bounds=bounds)`；附带 `frame_meta` 与 `scan_directions` |
| 合并 | L289-299 | Debug 时 `save_json` 到 `merge_json/`（前缀 `mergn`、`fram`、`result`）；`ChatJsonMerger().merge(primary_ocr, frame_ocr)` |
| 组装 | L303-336 | `conversation`=messages，`reconstruction`=除 messages 外的其余字段，`quality` 为各阶段计数 |

### 3. `ChatJsonMerger` 内部逻辑（`utils/merge_chat_json.py`）

1. `merge()` [L343-370]
   - `deepcopy` 输入 → `_normalize_records`（统一 `sender`/`content`/`time_separators`，补默认 `file_name`）。
   - `_collect_confirmed_pairs`：为每帧预建 `Row`（按 `position` 自上而下排序，计算严格键 `(sender, kind, body)`、可匹配长度、当前时间、最近的上方时间分隔符），并收集"相邻两条都带时间且非冲突"的 `(key,time,key,time)` 证据对。
   - `_build_primary_sequence`：把长图当文件序列 `make_mainline`（`overlap` 折叠相邻长图尾首重叠）→ 每条消息生成 `message_no`、`sources`、`time_status`（`original`/`missing`）。
   - **增量合并**：逐帧 `_merge_frame`（L372-390）：`_match_sequence` → `_merge_matched_messages` → `_complete_timestamps` → `_insert_missing_messages`；未处理完的帧消息留作 `pending`。
   - `_retry_unmatched_records`：所有帧处理完后再跑一次 `pending`；最后 `_build_result`。
2. `_match_message`（F07）[L654-709]
   - 发送人、左右方向（`_message_side`）、`msg_type` 必须一致；文本消息且不是 `[...]` 占位才比较内容。
   - 内容分级（`_content_match` L551-572）：原始一致=exact(1.0)；数字签名不一致直接拒绝（`_digit_signature` 保留数字分组、日期单位、货币符号）；标准化后一致=normalized(0.98)；短文本（≤3 字）不模糊；4-7 字要求编辑距离≤1；≥8 字要求相似度≥0.85。
   - 时间只做冲突标记（`timestamp_conflict`），不参与硬条件。
3. `_match_sequence`（F08）[L711-847]
   - 按阅读顺序（`y` 排序）建立 `primary × frame` 权重矩阵，权重为 `(round(weight*10000), time_score)`，其中 `time_score = 同时间(1) - 冲突(1)`。
   - 正/反两次 DP 求最优值（`dp`、`suffix`），枚举所有位于最优路径上的候选边 `possible`，判断每条边是否 `mandatory`（不能被跳过且唯一伙伴）。
   - `reliable` = mandatory 中的 exact/normalized；确认条件：`len(reliable) >= 2` 或唯一可靠长锚点（标准化后 ≥8 字）。
   - 模糊匹配必须被可靠锚点"前后夹住"才进入 `matched_pairs`。
   - `matched_pairs` 计算 `matched_run`、`hit`（含 `file_id`、`frame_index`、`time`、`separator`、`evidence` 等）。
   - `insertions`：仅在 `len(reliable) >= 2`、两侧锚点相邻且缺口内没有任何"最优路径候选"时生成 `prepend`/`middle`/`append`。
4. `_merge_matched_messages`（F09）[L849-873]：把 `hit` 追加到主线消息的 `sources` 与 `frame_hits`（去重）。
5. `_complete_timestamps`（F10）[L875-929]
   - 汇总当帧命中，`original = message.setdefault("original_timestamp", raw)` 始终从原始 OCR 值重算；
   - `resolve(row, evidence, ambiguous, require_separator=False)` [L237-259]：有原始时间→`original`/`original_conflict`；无时间且无命中→`unmatched`/`ambiguous`；多值或分隔符冲突→`time_conflict`；唯一值→`filled_from_frame`。
   - 统一做一次顺序检查：出现时间倒退则记 `reversals` 并标记 `order_conflict`（不清空时间）。
6. `_insert_missing_messages`（F11）[L931-994]：按 `insert_at` 插回主线；同一缺口来自同帧的多块方案签名不一致则整段放弃；`_apply_insert_time` 只做越界标记。
7. `_build_result`（F13）[L1054-1121]：重算统计、再扫一次顺序冲突、输出 `summary / messages / conflicts / unmatched_records`。

---

## 三、问题清单

> 严重级别：P1 = 影响功能正确性/可直接触发数据错误；P2 = 特定场景或边界下的正确性/健壮性风险；P3 = 可维护性、指标口径或低风险瑕疵。

### P1-1 `--platform` 无法让"未被检测为微信/QQ"的聊天录屏进入处理流程

- 位置：`business/video_business.py:50-54`、`business/video_business.py:61`、`business/classifier_frames.py:129-154`
- 现况：`classify_video` 只有在 `detect_chat_video` 命中 `wechat`/`qq` 时才返回 `type="CHAT"`，否则返回 `NON_CHAT`（平台 `UNKNOWN`）。
  `process_video` 只在 `classification.type == "CHAT"` 分支里应用 `--platform` 覆盖，随后 `if classification.type == "CHAT"` 才执行聊天处理。
- 影响：CLI 的 `--platform GENERIC|TELEGRAM` 对非微信/QQ 界面（Telegram、通用聊天界面、检测器漏检的微信录屏）完全无效，会直接返回 `SKIPPED`；且 `--platform` 传入非法值时在 `NON_CHAT` 分支下也不会校验。
- 建议：明确 `--platform` 的语义。如果它是"强制指定平台并进入聊天处理"，应在 `classification.type != "CHAT"` 且显式传了 `platform` 时构造 `CHAT` 分类（并给出合理的边界比例来源或走 `crop_chat_frames` 的自动检测路径）；如果只是"覆盖已检测出的平台"，应在 CLI 帮助中写明并统一校验时机。

### P1-2 缺失消息插入时未与主线已有消息做去重，可能重复插入

- 位置：`utils/merge_chat_json.py:823`（`_valid_insert_block(frame_messages, block, set())`）、`utils/merge_chat_json.py:946`（`_prepare_insert_block(block, set())`）
- 现况：两个函数都预留了 `existing_keys` 参数用于过滤"已存在于主线的消息"，但唯一调用点都传入空集合 `set()`，导致去重分支永远不会生效。
- 触发场景：主线 `A B C`，截图 `A B C B`（末尾多出与 B 相同的消息）。LCS 最优路径只匹配 `A B C`，末尾 `B` 不在 `possible` 中，满足插入条件 `not any(j in possible ...)`，于是 `append` 会在主线尾部再插入一条重复的 `B`。头部重复（截图 `B A B C`）同理。
- 影响：违反"不确定就不插入"的原则，输出聊天记录出现重复消息。
- 建议：在 `_match_sequence` 生成 `insertions` 时或 `_insert_missing_messages` 执行前，基于当前 `messages` 构建 `existing_keys = {self._identity_key(m) ...}` 传入；至少排除与主线（含已插入）同发送人、同标准化内容的消息。

### P1-3 `video_business.py` 尾部约 210 行是引用了不存在模块的废弃代码

- 位置：`business/video_business.py:385-596`（`_process_chat`、`_recognize_selected_frames`、`_comparison_result`、`_match_conversations`）
- 现况：`_process_chat` 内部 `from utilsBk.align import ...` 等 4 个导入（L397-400），当前仓库不存在 `utilsBk` 包；且该块使用的是旧版对话结构（`speaker`、`text`、`side`、`message_time`），与现行 `sender`/`content`/`timestamp` 不一致。全仓库没有对 `_process_chat`、`_comparison_result` 的调用。
- 影响：读者会误以为存在第二套"关键帧实验 / 全量 OCR 对比"链路；一旦有人误用立即 `ImportError`。同时导致 `deepcopy`、`iter_sampled_frames`、`recognize_chat_frame` 成为无用导入。
- 建议：删除该块及无用导入；如确需保留实验能力，迁到独立模块并修复导入与字段。

### P2-1 增量合并时 `time_status="inserted"` 会被下一帧的补时间阶段覆盖

- 位置：`utils/merge_chat_json.py:895-911`（`_complete_timestamps` 全量遍历 `messages`）、`utils/merge_chat_json.py:1029-1033`
- 现况：第 N 帧插入的消息带有 `inserted=True`、`time_status="inserted"`。到第 N+1 帧执行 `_merge_frame` → `_complete_timestamps` 时，会重新遍历所有消息；插入消息 `original_timestamp` 被设为它自己的截图时间，`resolve` 因 `row.time` 非空返回 `("original", None)`，于是 `time_status` 被改写成 `"original"`（或 `"original_conflict"`）。
- 影响：`status_counts` 丢失 `"inserted"` 口径；若插入时被标为 `"order_conflict"`，下一帧也会被 `resolve` 重新覆写，只有当前次扫描仍检测到时间倒退时才会重新标回，状态不稳定。
- 建议：`_complete_timestamps` 遇到 `message.get("inserted")` 时跳过状态重算（或保留 `"inserted"` 作为终态），只在必要时追加冲突标记；同时评估是否只对当帧涉及的主线消息做重算，降低无谓遍历。

### P2-2 分类为 CHAT 但视觉有效帧为空时，整个流程异常中断

- 位置：`business/video_business.py:111-128`、`utils/updown_check.py:44-45,67-68`
- 现况：`valid_frames_dir` 中没有任何帧通过 `is_chat_observation` 时，`crop_chat_frames` 直接 `raise ValueError("没有可裁剪的图片")`，`process_video` 进入异常分支并向上抛出。类似地，`valid_frames_dir` 里的帧若尺寸不一致也会抛错（`updown_check.py:77-78`）。
- 影响：检测器与帧级视觉判定口径不一致时（见 P2-6），单个坏帧/转场帧会导致整段视频处理失败，而不是返回部分结果或 `SKIPPED`。
- 建议：为空/全被过滤的情况定义明确的业务返回（例如 `processing.status="SKIPPED"` 或空 `conversation` 加 `quality` 说明），仅在真正的系统错误时抛异常。

### P2-3 长图方向为 `mixed` / `unknown` 时不做分段顺序校正

- 位置：`business/video_business.py:209-212`、`utils/merge_long_image.py:836-843`
- 现况：`merge_chat_images(type="auto")` 返回的 `direction` 可能是 `up`、`down`、`mixed`、`unknown`；当前只有 `direction == "up"` 时反转 `merged_images`，`mixed`/`unknown` 按生成顺序直接 OCR。
- 影响：`mixed`（既有向上又有向下扩展）或 `unknown`（接缝未证实或断缝占优）时，多张长图之间的时间顺序未经验证，可能按错误顺序拼接 `primary_ocr`，进而导致 `ChatJsonMerger` 的主线顺序错误（`merge_chat_json` 只负责长图内部及跨长图重叠折叠，不重排长图）。
- 建议：对 `mixed`/`unknown` 显式处理：例如按每张长图首条消息的帧时间（`timestamp_start_seconds`）排序，或在 `quality` 中标记并在合并前用帧时间校验长图顺序。

### P2-4 消息未能命中任何 `source_mappings` 区间时，元数据被静默丢弃

- 位置：`business/video_business.py:229-249`
- 现况：`center_y` 无法落入任何 `y_start <= center_y < y_end` 时执行 `continue`，该消息不写 `source_file`、`ocr_source_file`、`frame_index`、`timestamp_seconds` 和 `**primary_meta`。后续 `ChatJsonMerger._build_primary_sequence` 只会 `setdefault("source_file", row.refs[0]["file_name"])`，`refs[0]["file_name"]` 是长图文件名，其他字段（`sequence_role`、`direction`、`frame_index`、`timestamp_seconds`）保持缺失。
- 影响：输出 `observations` 中部分消息字段不完整，溯源与下游统计（按帧统计、时间对齐）会漏掉这些消息；若大面积失配（例如 `source_mappings` 为空），整张长图的消息都没有逐帧来源。
- 建议：`continue` 时至少补齐默认元数据（`source_file=merged_path.name`、`**primary_meta`、`frame_index=None`），并在 `quality` 中记录未映射消息数；同时核查 `source_mappings` 的 `y_start/y_end` 与长图 OCR 坐标是否始终一致。

### P2-5 上游边界/清晰度阈值硬编码，换分辨率或换平台 UI 时易误裁/误删

- 位置：`utils/updown_check.py:136-137,169-170`（顶部搜索 9%–10.5%、底部 86%–94%）、`utils/filter_chat_keyframes.py:38`（`BLUR_THRESHOLD = 5000.0`，Laplacian 方差绝对值）、`business/video_business.py:145`（pHash 阈值 0.95）、`utils/video_ffmpeg.py:320-322`（位移比例 0.35/0.70）
- 影响：这些阈值对分辨率和 UI 布局敏感。例如：顶部标题栏比例不同，`calculate_chat_ui_bounds` 可能把分割线误判到标题文字区域或正文首行，`crop_chat_frames` 用该比例统一裁剪后会裁掉消息或带入输入栏；高清视频的 Laplacian 方差天然更高，低清视频则可能全部被判模糊。
- 建议：将阈值按分辨率/平台配置化，并补充非 1080p、不同平台 UI 的样本回归。

### P2-6 `is_chat_observation` 存在两份语义不同的同名实现

- 位置：`utils/filter_chat_keyframes.py:931-951`（`top_valid && bottom_valid && bubbles_valid`）与 `utils/ocr_frame.py:77-103`（`is_chat_frame` 或 `left/right` 计数或 `bubble_count>=2 && score>=0.55`）
- 现况：`video_business` 导入前者，`utils/classifier.py:39` 导入后者，两边对同一帧可能给出不同判定。
- 影响：分类/有效帧过滤/其他调用方口径不一致，容易导致"分类为 CHAT 但有效帧全被过滤"（与 P2-2 叠加）或维护时改错函数。
- 建议：统一为一处实现（或至少重命名区分），明确唯一判定口径。

### P2-7 `merge_chat_json` 中多个已实现未使用的函数，短年份校正与跨接缝时间继承实际未生效

- 位置：`utils/merge_chat_json.py:155-177`（`reconcile_short_years`）、`262-276`（`check_order`）、`279-308`（`context_bridge`）、`311-337`（`inherit_context`）；`resolve` 的 `require_separator` 在 L904 恒传 `False`，`unverified_time` 分支不可达；`self._rows/_groups`（L640）只赋值未读取。
- 影响：设计意图中的"短日期跨年校正""跨长图接缝上下文时间继承""统一顺序预检"都不在当前执行路径上；如果这些是刻意回退，应删除死代码避免误读；如果是遗漏，则会丢失跨年/跨段场景的补时间能力。
- 建议：确认意图后二选一：接回调用（在 `_build_primary_sequence` 调 `reconcile_short_years`、在 `_complete_timestamps` 中用 `check_order`/`inherit_context` 或删除），并补充对应的单测。

### P3-1 `quality` 指标口径易误导

- 位置：`business/video_business.py:57-59,303-335`
- `classifier_frames` 固定为 `min(3, frame_count)`，但检测命中即停，实际可能只取 1 帧；且实际采样点是 20/50/80，而 `classifier_frames.py` 的模块注释和 `RATIOS=(0.4,0.5,0.6)` 与实际不一致。
- `ocr_frames = len(frame_records)`，其中 `frame_records = [*primary_ocr, *frame_ocr]`，统计的是"OCR 记录数（长图 + 单帧）"，不是帧数；`keyframes = len(up_frames)+len(down_frames)` 会把同时出现在两路的帧重复计数。
- 建议：按真实口径拆分为 `long_image_ocr_count`、`single_frame_ocr_count`、`sampled_frames`、`unique_keyframes` 等，并修正注释。

### P3-2 Debug 文件名前缀疑似拼写错误，且 `merge_json` 目录不在阶段目录清单中

- 位置：`business/video_business.py:291-293`（`prefix="mergn"`、`"fram"`）
- 影响：与设计文档示例 `merge1.json`、`frame1.json` 不一致；目录创建在 `long_images` 的同级，但 `KeyframeRunLog.stage_directories` 未包含它，`record_artifact_counts()` 统计不到。
- 建议：改为 `merge`、`frame`，并把 `merge_json` 纳入阶段目录或在文档中说明。

### P3-3 长图拼接按目录而非按 `primary_frames` 列表执行

- 位置：`business/video_business.py:191-199` → `utils/merge_long_image.py:601`
- 现况：`merge_chat_images(path=primary_frames[0].parent, ...)` 会读取目录下所有图片；`source_identity` 只覆盖 `primary_frames`。
- 影响：当前目录内容与 `primary_frames` 恰好一致；若以后目录里混入其他图片（手工放入、调试残留），长图会包含未知来源帧，而这些帧的消息映射不到 `source_identity`（`frame_index=None`）。
- 建议：给 `merge_chat_images` 增加可选的显式文件列表参数，或调用前校验目录内容。

### P3-4 主方向关键帧会被重复 OCR

- 位置：`business/video_business.py:252-287`
- 现况：`frame_paths` 合并正反向关键帧后对每个唯一帧调用 `ocr_frame`，其中也包含已拼进长图的 `primary_frames`。
- 影响：OCR 是整条链路最贵的步骤，主方向关键帧被 OCR 两次（长图一次 + 单帧一次）。从代码意图看，单帧 OCR 用于给合并阶段提供独立的"带时间分隔符的帧观察"，但如果是性能敏感场景，需确认是否必要或改为只 OCR 未进入长图的帧。
- 建议：结合真实样本验证"主方向单帧 OCR 对时间补全的增益"，若无显著增益则只 OCR 次方向帧。

### P3-5 每次运行都会保留全部阶段图片，缺少清理策略

- 位置：`utils/run_artifacts.py:17-45`
- 现况：每次运行新建 `run_id` 目录并保留 `frames/`、`frames_valid/`、`frames_cropped/`、`frames_deduplicated/`、`keyframes_forward/`、`keyframes_reverse/`、`long_images/`、`summary/` 等全部产物，无保留数量/生命周期控制。
- 建议：确认是否需要按时间清理旧 run 或提供只保留 Debug 产物的开关。

### P3-6 `_frame_identity` 与 `frame_file_sort_key` 对文件名的兼容不一致

- 位置：`business/video_business.py:339-343`、`utils/frame_sort.py:10-35`
- `frame_file_sort_key` 支持 `frame-`、下划线变体及前置前缀；`_frame_identity` 只匹配 `frame_(\d+)_(\d+(\.\d+)?)s` 的 `fullmatch`，不匹配时回退为排序序号和 `0.0` 秒。若上游命名规则变化，排序仍按时间，但 `frame_index`/`timestamp_seconds` 会退化。
- 建议：复用同一套正则或把解析结果抽到 `frame_sort.py`。

### P3-7 旧链路模块仍被 `main.py` 间接导入，存在两套合并实现

- 位置：`main.py:9` → `business/chat_summary.py:10-13` → `utils/ocr_Chat.py`、`utils/chat_message_fusion.py`、`utils/chat_summary_rebuilder.py`
- 现况：正式链路用 `ChatJsonMerger`（`utils/merge_chat_json.py`），但 `main.py` 为了 `log_conversation_json` 导入 `business/chat_summary.py`，后者在模块顶层导入旧 OCR/合并链路；`utils/chat_message_fusion.py` 也导出同名 `reconcile_chat_messages`。
- 影响：导入期加载无关重模块；后续维护容易改错文件；两套合并语义不同（旧版按 sender+content 严格匹配补时间，新版按 LCS 上下文匹配）。
- 建议：把 `log_conversation_json` 移到独立轻量模块；退役旧链路或清晰标注 legacy。

### P3-8 异常处理中 `run_log.finish` 可能掩盖原始异常

- 位置：`business/video_business.py:80-85`
- `except` 分支里再次调用 `run_log.finish(...)`，若写盘失败（磁盘满、权限）会抛出新的异常替换原始异常，丢失根因。
- 建议：`try/finally` 或捕获 `finish` 的异常并记录日志后再 `raise` 原始异常。

---

## 四、值得保留的设计

1. **主次分明**：长图负责定主线顺序，单帧只提供时间证据，不重排主线；`ChatJsonMerger` 输出保留 `sources` 溯源。
2. **保守匹配**：F07 分级匹配 + 数字签名保护（避免 `1000元` 与 `100元` 误合并）；F08 Weighted LCS 只在"两端可靠锚点/唯一长锚点"时确认，歧义边不参与合并和插入。
3. **失败关闭**：视觉特征缺失时 `is_chat_observation` 返回 `False`，不凭 OCR 内容猜测。
4. **重算基准稳定**：`original_timestamp` 固化原始 OCR 值，后续多帧证据都从原始值重算，不会因为上一帧的临时补值污染判断。
5. **可复现**：`load_json`/`save_json` 支持脱离视频抽帧/OCR 独立调试 `ChatJsonMerger`；帧排序统一按视频时间且对回退、补采、重名有处理。

---

## 五、建议处理顺序

1. **P1-1**（`--platform` 语义）与 **P1-2**（插入去重）——直接关系功能正确性，建议先修并补单测（`test_merge_chat_json.py` 已有框架，可增加"尾部/头部重复消息不插入"用例）。
2. **P2-1**（inserted 状态被覆盖）、**P2-2**（空有效帧处理）、**P2-4**（元数据丢失）——修复成本低，补断言即可。
3. **P2-3**（`mixed`/`unknown` 长图排序）、**P2-7**（死代码/未生效功能确认）——需要产品/算法确认设计意图后处理。
4. **P1-3**（清理 video_business 尾部死代码）与 **P2-6**（统一 `is_chat_observation`）、P3 项——清理与口径统一。

---

## 六、建议补充的测试

| 场景 | 期望 |
| --- | --- |
| `--platform GENERIC` + 非微信/QQ 聊天视频 | 按确认后的语义：要么进入 CHAT 流程，要么明确报错/跳过原因 |
| 长图 `A B C`，截图 `A B C B` / `B A B C` | 不插入重复 `B` |
| 多帧输入（≥2 帧）且第 1 帧触发插入 | 最终插入消息 `time_status` 仍为 `inserted`，不随帧数变化 |
| `valid_frames_dir` 为空 | 返回结构化结果而非异常 |
| `merge_chat_images` 返回 `direction="mixed"` | 长图按可验证的顺序进入主线 |
| 长图消息 `center_y` 落在所有 `source_mappings` 外 | 消息仍带 `sequence_role`/`source_file` 等基础元数据，并在 `quality` 中计数 |