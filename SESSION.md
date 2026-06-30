# 当前目标

完成 ROI-ACT 数据集 `top/angle` 物理命名迁移，并调整迁移后的 ACT 配置，使 `top` 表示物理 top 相机、`angle` 表示物理 wrist 相机。

# 已完成内容

- 两组 1000-epoch 训练已完成：
  - top-only ROI：`checkpoints/act_roi_top_v1_chunk60_batch16_gpu1`，best `val_loss=0.139061 @ epoch 948`。
  - dual ROI：`checkpoints/act_dual_roi_v1_chunk60_batch16_gpu0`，best `val_loss=0.143313 @ epoch 972`。
- 定位曲线断档根因：训练循环每次从 `range(num_epochs)` 的 0 开始，`plot_history()` 只使用当前 run 的内存历史，忽略已经追加存在的 `history.jsonl`。
- 实现续训历史读取：
  - 从 `history.jsonl` 计算 `start_epoch=max(epoch)+1`。
  - 从历史 `val_loss` 中恢复 best epoch 和 best loss。
  - 传入 `--resume_from` 时，`--num_epochs 20000` 表示总训练目标 20000，不是额外 20000。
- 修复续训时 train epoch summary 的切片 bug：不再用绝对 epoch 去切当前 run 的内存 batch history，而是每个 epoch 独立收集 batch summary 后求均值。
- 修改画图逻辑：如果存在 `history.jsonl`，优先按真实 `epoch` 横轴绘制 `train_val_*_seed_0.png`，因此续训曲线会接上旧的 0-999 epoch。
- 防止续训未刷新 best 时覆盖已有最佳模型：只有本轮刷新 best 才写新 best state；否则保留已有 `policy_best.ckpt`。
- 更新启动脚本：
  - `scripts/run_roi_act_ablation_gpu1.sh`：续训到总 20000 epochs，发现 `policy_last.ckpt` 自动传 `--resume_from`，日志追加写入。
  - `scripts/run_dual_roi_act_gpu0.sh`：同上。
- 新增单元测试 `tests/test_training_resume_history.py`，覆盖续训起点/best 恢复和真实 epoch 画图。
- 回归验证通过：`python -m unittest tests/test_training_resume_history.py tests/test_roi_act_integration.py tests/test_roi_preprocessing.py`，共 51 项通过。
- 已启动续训：
  - top-only ROI 已从 epoch 1000 继续，日志确认已写到 epoch 1008；当前 Python 进程 PID `629536`。
  - dual ROI 已从 epoch 1000 继续，日志确认进入 epoch 1001；当前 Python 进程 PID `631751`。
- 服务器再次重启后，两组训练进程均已消失；检查确认最新可恢复 checkpoint 均为 `policy_epoch_1000_seed_0.ckpt`。
- 重启前 history 比 checkpoint 多写了少量 epoch，且 dual history 尾部有空字节/半截写入；已备份并回退到 `epoch <= 1000`：
  - top backup：`checkpoints/act_roi_top_v1_chunk60_batch16_gpu1/history_before_reboot_trim_to_epoch1000.jsonl`，保留 1001 条，丢弃 15 条未落盘权重对应记录。
  - dual backup：`checkpoints/act_dual_roi_v1_chunk60_batch16_gpu0/history_before_reboot_trim_to_epoch1000.jsonl`，保留 1001 条，丢弃 7 条未落盘权重/坏行记录。
- 增强 history 读取：自动跳过空字节和中断写入的坏 JSONL 行，避免服务器断电后续训元数据读取失败。
- 更新训练脚本：优先选择数字 epoch 最大的 `policy_epoch_*_seed_0.ckpt` 作为 resume checkpoint；没有 epoch checkpoint 时才退回 `policy_last.ckpt`。
- 已重新启动 20000-epoch 续训：
  - top-only ROI：PID `17503`，从 `policy_epoch_1000_seed_0.ckpt` 恢复，日志确认从 epoch 1001 开始。
  - dual ROI：PID `18161`，从 `policy_epoch_1000_seed_0.ckpt` 恢复，日志确认从 epoch 1001 开始。
- 2026-06-29 执行 `top/angle` 数据迁移前检查：没有 ROI-ACT 训练进程在运行。
- 新增迁移脚本 `scripts/swap_top_angle_camera_keys.py`，通过 HDF5 link rename 交换 `/observations/images/top` 与 `/observations/images/angle`，不复制 321G 图像数据。
- 已对 198 个 episode 全部完成迁移：`swapped=198 skipped=0`。
- 迁移 manifest 写入：`/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21_roi/top_angle_swap_manifest_2026-06-29.jsonl`。
- 每个 episode 的 `/observations/images` group 已写入 `top_angle_swapped_to_physical_names=True` 标记。
- 全量结构验证通过：198 个 episode 中 `top` 与 `top_roi/top_roi_state` 等长，`angle` 与 `wrist_roi/wrist_roi_state` 等长，临时 key 残留为 0。
- 迁移后物理命名：
  - `/observations/images/top`：物理 top/global。
  - `/observations/images/angle`：物理 wrist/global。
  - `/observations/images/top_roi`：来自物理 top。
  - `/observations/images/wrist_roi`：来自物理 wrist。
- 更新 ACT 训练配置：
  - top-only ROI：`camera_names=['top','angle','top_roi']`，`camera_backbone_ids=[0,1,0]`。
  - dual ROI：`camera_names=['top','angle','top_roi','wrist_roi']`，`camera_backbone_ids=[0,1,0,1]`。
- 更新 ROI 预处理脚本：未来 `top_roi` 从 `/observations/images/top` 生成，`wrist_roi` 从 `/observations/images/angle` 生成。

# 修改的文件

- `imitate_episodes.py`
- `scripts/run_roi_act_ablation_gpu1.sh`
- `scripts/run_dual_roi_act_gpu0.sh`
- `tests/test_training_resume_history.py`
- `scripts/swap_top_angle_camera_keys.py`
- `scripts/preprocess_add_top_roi.py`
- `real_constants.py`
- `docs/superpowers/specs/2026-06-24-roi-act-data-preprocessing-design.md`
- `docs/superpowers/specs/2026-06-25-roi-act-model-integration-design.md`
- `docs/superpowers/specs/2026-06-25-dual-roi-act-design.md`
- `SESSION.md`

# 重要设计决策

- `--num_epochs` 在续训时按“总目标 epoch”解释；已有 1000 条 history 时，`--num_epochs 20000` 实际执行 epoch 1000 到 19999。
- 续训曲线以 `history.jsonl` 为单一事实来源，避免内存历史和多段训练日志导致横轴断裂。
- `history.jsonl` 继续追加，不清空旧记录；`train.log` 也继续追加，保留完整训练过程。
- best checkpoint 不因续训启动而重置；只有验证 loss 低于历史 best 时才更新 best state。
- 当前续训仍只恢复模型权重，不恢复 optimizer state；这是现有 ACT 训练框架的限制。后续如需更严格续训，需要保存包含 optimizer、epoch、best 的完整 checkpoint。
- 服务器重启后必须让 history 回退到最新可恢复 checkpoint 对应 epoch；否则曲线会记录已经丢失的模型训练状态，和后续权重不一致。
- 启动脚本优先恢复最新 epoch checkpoint，而不是 `policy_last.ckpt`，因为长训中 `policy_last.ckpt` 只在训练自然结束时写入。
- `top/angle` 迁移后，旧 ROI-ACT checkpoint 仍是按迁移前物理语义训练出来的，不应继续续训；后续需要新实验目录重新训练，形成干净对照。
- Receiver 的 `act_roi_top_v1/act_dual_roi_v1` 仍指向旧 checkpoint，暂不改成新语义；等新 checkpoint 训练完成后再更新 Receiver 配置。

# 待办事项

- 使用迁移后的物理命名数据重新启动 top-only ROI 与 dual ROI 新实验目录。
- 定期比较迁移后 top-only ROI 与 dual ROI 的 best `val_l1`、best epoch 和实机候选优先级。
- 后续补充完整 resume checkpoint 格式，保存 optimizer/scheduler/current epoch/best state。

# 下一步建议

下一步建议新开 checkpoint 目录，使用迁移后的数据从头训练 top-only ROI 和 dual ROI；不要从旧 `act_roi_top_v1` / `act_dual_roi_v1` checkpoint 续训。
