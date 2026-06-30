# ROI Temporal Gating Design

## Goal

修复 top ROI 在 YOLO 重新检测时发生远距离错误跳转的问题，使 ROI 在连续跟踪、短时漏检和脑片跨培养皿转移三种情况下都保持稳定。

本阶段只修改 ROI 数据预处理，不修改 ACT loader、模型结构、action、loss 或 wrist ROI 逻辑。

## Confirmed Decisions

- 采用分阶段时序关联门控。
- top 有效工作区使用归一化范围：
  - `x=[0.05,0.95]`
  - `y=[0.42,0.98]`
- 正常关联半径为 `120 px`。
- 长期丢失后的远距离候选需要连续 `3` 帧确认。
- 三帧候选中心的相邻距离不得超过 `50 px`。
- 第一版 ROI-ACT 只使用修复后的 top ROI；wrist ROI 暂不改变。

## Root Cause

当前预处理器对每帧只保留最高置信度的 class 0 检测，并无条件交给 tracker。它没有检查候选位置是否符合上一帧运动趋势，也没有限制 top 相机的有效工作区域。

因此，单帧低质量检测可能把 ROI 从培养皿跳到图像顶部设备或边缘。之后如果 YOLO 再次漏检，tracker 会把错误中心冻结并持续生成无效 ROI。

## Architecture

### Candidate Detector

`YoloSampleDetector` 不再返回单个最高置信度检测，而是返回当前帧所有满足以下条件的候选：

- `class_id=0`
- `confidence >= 0.25`

top associator 再执行工作区过滤。wrist 不经过 associator，继续从 detector 输出中选择最高置信度候选。

### Temporal Association Gate

新增独立的 top candidate associator，位于 YOLO detector 与 `StableCenterTracker` 之间。

输入：

- 当前帧全部有效候选
- tracker 当前中心、速度、missing count 和是否已有可靠目标

associator 首先拒绝中心位于 top 有效工作区外的候选，再执行时序关联。

输出：

- 一个被接受的 detection；或
- `None`，表示当前帧按漏检处理

该组件只决定检测是否可信，不负责 ROI crop、EMA 平滑或 missing-frame motion prediction。

### Tracker

`StableCenterTracker` 保持现有职责：

- 接受可信 detection 后执行 prediction-aware EMA。
- detection 为 `None` 时执行速度预测、衰减和 lost 冻结。
- top tracker 的中心始终 clamp 在与 associator 相同的有效工作区内，防止 missing-frame 速度预测漂出工作区；wrist tracker 仍使用完整图像边界。
- 生成 center、velocity、status 和 8D `roi_state`。

## State Machine

### Uninitialized

tracker 尚未建立可靠目标时：

1. 过滤工作区外候选。
2. 最高置信度候选进入 pending reacquisition。
3. 连续 3 帧候选中心距离均不超过 50 px 后确认。
4. 前两帧继续向 tracker 传入 `None`，ROI 保持图像中心并标记 lost。
5. 第三帧以三个中心的平均值作为首次检测中心，置信度使用第三帧候选值。

若候选中断、离开工作区或与 pending 中心相差超过 50 px，清空并重新开始计数。
YOLO 推理异常与空候选帧语义相同，也会中断 pending 连续确认。

### Tracking And Short Missing

tracker 已有可靠目标，且 `missing_count <= long_missing` 时：

1. 预测中心为 `center + velocity`。
2. 仅保留距离预测中心不超过 120 px 的候选。
3. 若存在多个候选，首先选择距离最近者；距离相同时选择 confidence 更高者。
4. 接受候选后清空 pending reacquisition。
5. 没有候选通过时向 tracker 传入 `None`。

这一阶段不允许远距离跳转。

### Long Lost

当 tracker 已有目标且 `missing_count > long_missing` 时：

1. 仍优先接受预测或冻结中心 120 px 内的候选，可立即恢复。
2. 其他工作区内候选可进入 pending reacquisition。
3. pending 候选连续 3 帧中心相差不超过 50 px 后确认。
4. 确认中心使用三帧中心平均值。
5. 确认后将其视为一条新轨迹：直接采用确认中心并把 velocity 清零，不对旧冻结中心和新中心之间的位移做 EMA 或速度估计。
6. 确认前继续向 tracker 传入 `None`，保持旧 ROI 冻结。

如果同一帧有多个远距离候选，选择与 pending 中心最近者；没有 pending 时选择 confidence 最高者。

## Status And ROI State Semantics

- 只有通过关联门控并实际送入 tracker 的 detection 才标记为 `detected`。
- pending 的前两帧不算 detected，仍按照 tracker 当前阶段标记为 tracked 或 lost。
- 首次确认和 long-lost 重捕获会重置 tracker 中心与速度，避免跨区域位移在下一次漏检时被错误外推。
- 被工作区或距离门控拒绝的 YOLO 框不写入 `top_roi_conf`。
- `roi_state` 仍为：

```text
[
  cx / W,
  cy / H,
  conf,
  vx / W,
  vy / H,
  is_detected,
  is_tracked,
  is_lost
]
```

不增加维度，不改变下游数据格式。

## CLI

新增 top gating 参数，默认启用：

```text
--top_gate_radius 120
--top_reacquire_frames 3
--top_reacquire_radius 50
--top_workspace_x_min 0.05
--top_workspace_x_max 0.95
--top_workspace_y_min 0.42
--top_workspace_y_max 0.98
```

新增 `--top_only`：

- 只运行 top YOLO 和 top tracker。
- 只替换 `top_roi`、`top_roi_state`、`top_roi_center`、`top_roi_status`、`top_roi_conf`。
- 保留 wrist ROI、原始图像、state、action 和其他 HDF5 数据。

## Safe Regeneration

全量修复直接作用于现有 ROI 数据集：

`/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21_roi`

每个 episode 使用现有原子更新方式：

1. 在同目录建立临时完整副本。
2. 只在临时文件中替换 top ROI 数据集。
3. 写入和验证成功后原子替换目标 episode。
4. 失败时删除临时文件，保留原 episode。

这样只需要单个 episode 的额外临时空间，不需要再复制一套 321G 数据。

## Tests

### Unit Tests

- 工作区外候选被拒绝。
- 120 px 内候选立即关联。
- 120 px 外单帧候选不改变 tracker 中心。
- 远距离候选连续 3 帧稳定后重新捕获。
- pending 候选位置不一致时重新计数。
- 近距离候选优先于 pending 远距离候选。
- 多个近距离候选选择距离最近者。
- pending 前两帧保持 tracked/lost，第三帧才是 detected。
- wrist 仍使用原最高置信度逻辑。

### Integration Tests

- `--top_only` 只替换 top ROI 数据，wrist ROI 和原始数据逐项保持不变。
- 两路相机长度不相等时仍分别保持源长度。
- episode 更新失败时原文件保持可读且内容不变。

### Dataset Validation

先处理并检查：

- `episode_139`
- `episode_104`
- `episode_197`
- `episode_88`
- `episode_53`

smoke test 通过后再处理全部 198 个 episode。

全量验收：

- 198 个 episode 处理成功，结构扫描 0 错误。
- 明显落入 top 工作区外的 accepted detection 为 0。
- 工作区外错误重新关联为 0。
- 所有 accepted center jump 超过 200 px 的事件必须来自连续 3 帧重新捕获，并生成审计图人工检查。
- `episode_139`、`episode_104`、`episode_197` 中已知的顶部或边缘误跳不再出现。

## Out Of Scope

- 不修改 wrist tracking。
- 不修改 YOLO 模型或重新训练检测器。
- 不加入光流、Kalman filter 或跨相机标定。
- 不修改 ROI 尺寸和 HDF5 schema。
- 不接入 ACT loader/model，直到修复后的全量 ROI 通过质量验收。
