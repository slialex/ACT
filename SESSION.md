# 当前目标

为现有 ACT 数据集设计 ROI-ACT 数据预处理方案，在不改变 ACT 主体结构的前提下，同时生成稳定的 top/wrist ROI 图像与低维 ROI tracking state。

# 已完成内容

- 核对目标 HDF5：图像键为 `/observations/images/top` 和 `/observations/images/angle`，每个 episode 当前为 `[T, 480, 640, 3] uint8`。
- 确认一次预处理同时生成 `top_roi` 和 `wrist_roi`。
- 确认 top/wrist 分别使用独立 YOLO 模型，只接受 `class_id=0`，置信度阈值为 `0.25`。
- 确认双路使用独立因果追踪器：检测时 EMA 平滑，短时丢检按速度预测并衰减，第 `long_missing+1` 帧起冻结最后中心并标记 lost。
- 确认首次检测前使用图像中心，保证 ROI/state 与原图严格等长。
- 完成正式设计文档：`docs/superpowers/specs/2026-06-24-roi-act-data-preprocessing-design.md`。

# 修改的文件

- `docs/superpowers/specs/2026-06-24-roi-act-data-preprocessing-design.md`
- `SESSION.md`

# 重要设计决策

- 本阶段只实现离线数据预处理，不修改 ACT backbone、Transformer、action horizon、loss 或 action representation。
- top 和 wrist tracker 状态完全独立，不做无标定依据的跨相机追踪。
- ROI 固定裁剪 `320x320`，边界使用 edge padding，再 resize 回原相机分辨率。
- 非 inplace 模式完整复制原 HDF5 后追加 ROI；inplace 也使用临时完整副本和原子替换，避免损坏数据。
- `short_missing` 只区分短时和衰减追踪阶段，两者均编码为 tracked；`long_missing+1` 起编码为 lost。

# 待办事项

- 用户审阅并批准 ROI-ACT preprocessing spec。
- 批准后使用 writing-plans 生成实现计划。
- 后续实现 `scripts/preprocess_add_top_roi.py`、tracker/crop 单元测试和 HDF5 集成测试。
- 先对 `episode_0.hdf5` 做 smoke test 和 ROI 可视化检查，再批量处理完整数据集。

# 下一步建议

请先审阅 `docs/superpowers/specs/2026-06-24-roi-act-data-preprocessing-design.md`；确认无修改后，再进入详细实现计划。
