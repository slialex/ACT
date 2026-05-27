# ACT Force-Aware Model Upgrade Design

## Overview

Upgrade the ACT model for the pick task (brush pen picking biological samples from water in petri dish, placing into water tray). Current success rate ~55%. Main failures: (1) pick without actually grabbing sample, (2) place never succeeds, robot repeats tiny motions.

The new raw data at `/home/franka3/Projects/data/raw_data/pick_human_brain_slice_2026_05_21/` (198 episodes) contains rich signals (force, torque, EE position, joint velocity) not used by the current model. This design adds force/torque awareness and enriched state input to address the specific failure modes.

---

## Section 1: Data Pipeline

### 1.1 Preprocessing

**New script:** `preprocess_raw_data.py`

Reads raw HDF5 from `raw_data/`, writes processed HDF5 to `/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21/`. Raw data is never modified.

Per-episode processing:

1. **Action conversion:** Raw action is 8-dim diff format (`action[t,:7] = qpos[t+1] - qpos[t]`, last dim always 0). Convert to next_qpos format, drop gripper dim:
   ```
   new_action[t] = qpos[t+1]   # 7-dim absolute next_qpos
   ```

2. **Time alignment:** Cameras at ~30Hz (753 frames), actions/qpos/qvel/force/ee_pos at ~100Hz (2468 frames). Use `cam0_timestamps/time_device` and `time_local` to find nearest-neighbor matches, aligning all signals to camera frame rate. Each episode produces `T_i` frames (varies per episode).

3. **Signal extraction:**
   - `qvel` → `/observations/qvel` (7 dims)
   - `ee_state/filtered_force` → `/observations/force` (3 dims)
   - `ee_state/pos` → `/observations/ee_pos` (3 dims)

4. **Output HDF5 structure (each episode):**
   ```
   ├── action               (T_i, 7)    ← next_qpos format
   ├── observations/
   │   ├── qpos             (T_i, 7)
   │   ├── qvel             (T_i, 7)    ← new
   │   ├── force            (T_i, 3)    ← new: filtered_force
   │   ├── ee_pos           (T_i, 3)    ← new: EE position
   │   └── images/
   │       ├── top           (T_i, 480, 640, 3)
   │       └── angle         (T_i, 480, 640, 3)
   ```
   Note: `T_i` varies per episode — handled by existing dynamic padding in `pad_collate`.

### 1.2 Dataset Loading Changes (`utils.py`)

- `EpisodicDataset.__getitem__`: additionally read qvel, force, ee_pos
- `get_norm_stats`: compute mean/std for qvel, force, ee_pos in addition to qpos and action
- `pad_collate`: return additional tensors `(images, qpos, qvel, force, ee_pos, actions_padded, is_pad)`

---

## Section 2: Model Architecture (`detr/models/detr_vae.py`)

### 2.1 Input Projection Expansion

Replace single `input_proj_robot_state = nn.Linear(7, hidden_dim)` with:

```python
self.input_proj_qpos  = nn.Linear(7, hidden_dim)   # joint position
self.input_proj_qvel  = nn.Linear(7, hidden_dim)   # joint velocity
self.input_proj_force = nn.Linear(3, hidden_dim)   # end-effector force
self.input_proj_ee    = nn.Linear(3, hidden_dim)   # end-effector position
```

### 2.2 Contact Indicator

Real-time contact detection from force norm:

```python
force_norm = torch.norm(force, dim=-1)                # (bs,)
is_contact = (force_norm > contact_threshold).float()  # (bs,)
contact_embed = self.contact_proj(is_contact.unsqueeze(-1))  # (bs, hidden_dim)
```

`contact_threshold` is computed as the median force norm across all training data.

### 2.3 Force Prediction Auxiliary Loss

From the CVAE latent z (which has seen the full action sequence), predict the force pattern:

```python
self.force_predictor = nn.Sequential(
    nn.Linear(latent_dim, 64),
    nn.ReLU(),
    nn.Linear(64, num_queries * 3)  # predicted force for each action chunk step
)
```

Training loss: `loss_force = MSE(force_pred, force_gt)` weighted by 0.01.

### 2.4 Transformer Input Assembly

**Before:** 3 token types → `[latent, qpos]` + image features
**After:** 7 token types → `[latent, qpos, qvel, force, ee_pos, contact]` + image features

`additional_pos_embed` changes from `nn.Embedding(2, hidden_dim)` to `nn.Embedding(6, hidden_dim)` (latent, qpos, qvel, force, ee_pos, contact).

### 2.5 Forward Signature Change

```python
# Before
def forward(self, qpos, image, env_state, actions=None, is_pad=None):

# After
def forward(self, qpos, qvel, force, ee_pos, image, env_state, actions=None, is_pad=None):
```

Returns: `(a_hat, is_pad_hat, (mu, logvar), force_pred)` — force_pred is None at inference time.

---

## Section 3: Policy & Training (`policy.py`, `imitate_episodes.py`)

### 3.1 Policy (`policy.py`)

`ACTPolicy.__call__` updated to:
- Accept qvel, force, ee_pos in addition to qpos, image
- Compute and return `loss_force` during training
- Total loss: `loss_l1 + kl_weight * loss_kl + force_weight * loss_force`

### 3.2 Training Loop (`imitate_episodes.py`)

- `forward_pass`: unpack new fields from dataloader, pass to policy
- Internal `state_dim` remains 7 for action output
- Training summary includes `force_loss` metric

### 3.3 Loss Weights

| Loss | Weight | Description |
|------|--------|-------------|
| `loss_l1` | 1.0 | Action prediction L1 |
| `loss_kl` | `kl_weight` (default 10) | VAE KL divergence |
| `loss_force` | 0.01 | Force prediction auxiliary MSE |

### 3.4 Evaluation

- `eval_bc`: load qvel, force, ee_pos from environment observations
- Inference: force_predictor not used, contact indicator computed from real-time force reading
- Contact threshold computed from training data statistics

---

## Section 4: Configuration (`real_constants.py`)

New task entry:

```python
'pick_brain_force_aware': {
    'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21',
    'num_episodes': 198,
    'episode_len': 2000,
    'camera_names': ['top', 'angle']
}
```

---

## Section 5: Files Changed

| File | Change |
|------|--------|
| `preprocess_raw_data.py` | **New** — raw data preprocessing script |
| `utils.py` | Modify `EpisodicDataset`, `get_norm_stats`, `pad_collate` to handle new signals |
| `detr/models/detr_vae.py` | Add input projections, contact indicator, force predictor; update `forward` |
| `policy.py` | Update `ACTPolicy.__call__` for new inputs and force loss |
| `imitate_episodes.py` | Update `forward_pass`, `eval_bc`, `train_bc` for new data fields |
| `real_constants.py` | Add new task config |

## Section 6: Invariants

- Raw data directory is never modified
- action_dim output remains 7 (joint positions only)
- Single-arm setup, camera names: `['top', 'angle']`
- Variable episode lengths handled by existing `pad_collate` dynamic padding
- Backbone (ResNet18), transformer config, and all existing hyperparameters stay the same
- KL weight, learning rate, chunk_size unchanged from current best config
