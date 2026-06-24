# 当前目标

实现 ROI-ACT 数据预处理，在不改变 ACT 主体结构的前提下，同时生成稳定的 top/wrist ROI 图像与低维 ROI tracking state。

# 已完成内容

- 核对目标 HDF5：图像键为 `/observations/images/top` 和 `/observations/images/angle`，每个 episode 当前为 `[T, 480, 640, 3] uint8`。
- 确认一次预处理同时生成 `top_roi` 和 `wrist_roi`。
- 确认 top/wrist 分别使用独立 YOLO 模型，只接受 `class_id=0`，置信度阈值为 `0.25`。
- 确认双路使用独立因果追踪器：检测时 EMA 平滑，短时丢检按速度预测并衰减，第 `long_missing+1` 帧起冻结最后中心并标记 lost。
- 确认首次检测前使用图像中心，保证 ROI/state 与原图严格等长。
- 完成正式设计文档：`docs/superpowers/specs/2026-06-24-roi-act-data-preprocessing-design.md`。
- 用户已批准设计并要求执行。
- 完成详细实现计划：`docs/superpowers/plans/2026-06-24-roi-act-data-preprocessing.md`，覆盖 tracker、crop、YOLO adapter、原子 HDF5 写入、CLI、测试与 episode_0 smoke test。
- 确认可用执行环境为 `/home/franka3/miniconda3/envs/yolov8/bin/python`，包含 Ultralytics 8.3.247、OpenCV 4.12.0 和 h5py 3.14.0；base Python 不包含 Ultralytics。
- 已实现 `scripts/preprocess_add_top_roi.py`：双独立 tracker、固定 ROI edge padding、双 YOLO adapter、原子 HDF5 复制/替换、双路统计和批处理 CLI。
- 已新增 `tests/test_roi_preprocessing.py`，16 项测试通过，覆盖 tracking、丢检预测、lost 冻结、边界 velocity、ROI padding、class 0 选择、HDF5 源文件保护、物理相机映射和路径安全。
- episode_0 第一次 smoke test 暴露 HDF5 历史标签与物理视角相反：`/observations/images/angle` 是物理 top，`/observations/images/top` 是物理 wrist。通过 contact sheet 和两个 YOLO 对两路图像的 2x2 交叉检测确认后已修正。
- 最终 episode_0 smoke test 通过：top detected/tracked/lost=`0.5618/0.1965/0.2417`，mean_conf=`0.7356`；wrist=`0.3108/0.2975/0.3918`，mean_conf=`0.5237`；两路 ROI shape 均为 `(753,480,640,3)`。
- smoke 输出结构验证通过，原 episode_0 没有新增 ROI group；contact sheet 位于 `/tmp/roi_act_smoke.Z3MBFu/contact_sheet_mapped.jpg`。

# 修改的文件

- `docs/superpowers/specs/2026-06-24-roi-act-data-preprocessing-design.md`
- `docs/superpowers/plans/2026-06-24-roi-act-data-preprocessing.md`
- `scripts/__init__.py`
- `scripts/preprocess_add_top_roi.py`
- `tests/test_roi_preprocessing.py`
- `SESSION.md`

# 重要设计决策

- 本阶段只实现离线数据预处理，不修改 ACT backbone、Transformer、action horizon、loss 或 action representation。
- top 和 wrist tracker 状态完全独立，不做无标定依据的跨相机追踪。
- ROI 固定裁剪改为 `320x240`，CLI 使用独立的 `--roi_width` 和 `--roi_height`；边界仍使用 edge padding，再 resize 回原相机分辨率。
- 非 inplace 模式完整复制原 HDF5 后追加 ROI；inplace 也使用临时完整副本和原子替换，避免损坏数据。
- `short_missing` 只区分短时和衰减追踪阶段，两者均编码为 tracked；`long_missing+1` 起编码为 lost。
- 目标数据集必须按物理视角映射：top YOLO 读取 HDF5 `angle`，wrist YOLO 读取 HDF5 `top`；输出仍命名为 `top_roi/wrist_roi`。
- tracker 中中心被图像边界 clamp 后，velocity 使用实际位移重新计算，避免持续向边界外预测。
- 完整 ROI 数据集预计约 333GiB，当前磁盘可用约 433GiB；首次全量处理会只剩约 100GiB，因此未自动启动。
- ROI 超出原图时不截断尺寸：先按目标 `320x240` 计算可能为负数或越过宽高的边界，再用 `cv2.BORDER_REPLICATE` 复制最邻近的边缘像素补齐，确保始终得到完整 `[240,320,3]` crop，最后 resize 回原始 `640x480`。
- 用户已批准 rectangular ROI spec；实现计划新增 Task 7，迁移 `--roi_size` 到 `--roi_width/--roi_height` 并重跑 episode_0。
- 已完成 rectangular ROI 迁移：CLI 现在使用 `--roi_width 320 --roi_height 240`，内部严格裁出 `[240,320,3]` 后 resize 回原图。
- 18 项 ROI preprocessing 测试通过；episode_0 smoke test 的双路检测/追踪统计与 square 版本一致。
- 320x240 可视化位于 `/tmp/roi_act_smoke.Z3MBFu/contact_sheet_320x240.jpg`，确认无黑边且横纵放大比例更一致。
- 首次全量转换启动后发现 84/198 个 episode 的两路相机长度相差 1-2 帧；转换已暂停，避免按旧安全检查漏掉这些文件。
- 修正策略：top/wrist ROI 分别严格匹配各自源相机长度，不再要求两路等长；不裁剪或改写任何原始 image/state/action 数据。
- 已用 19 项测试验证不等长相机流兼容，并提交 `6f84b3f fix: support unequal camera stream lengths`。
- 完整 198 episode 转换已在 tmux 会话 `roi_act_convert` 中重新启动，GPU 0 Python PID 为 `1191048`。
- 输出目录：`/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21_roi`；日志：同目录 `preprocess.log`；PID 文件：同目录 `preprocess.pid`。
- 已确认 `episode_1` 的 top/wrist 分别为 1006/1007 帧并成功生成对应 ROI，转换随后继续运行。

# 待办事项

- 数据生成完成后，再设计 ACT loader/model 对 `top_roi + roi_state` 的干净 ablation。
- 等待完整转换结束，检查 `Done: total=198 success=198 failed=0`、输出文件数和磁盘余量。

# 下一步建议

完整数据集转换正在后台运行。使用 `tmux attach -t roi_act_convert` 查看实时输出，或运行 `tail -f /home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21_roi/preprocess.log` 查看日志。
