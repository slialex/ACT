# ACT Force-Aware Model Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade ACT model with force/torque, joint velocity, and end-effector position inputs to improve success rate on the brain-slice pick task.

**Architecture:** Preprocess raw data once (action format conversion + time alignment), then extend DETRVAE with additional proprioceptive input tokens (qvel, force, ee_pos), a real-time contact indicator derived from force norm, and a force prediction auxiliary loss from the CVAE latent.

**Tech Stack:** PyTorch, h5py, ResNet18 backbone, DETR Transformer encoder-decoder

**Spec:** `docs/superpowers/specs/2026-05-27-act-force-aware-upgrade-design.md`

---

### Task 1: Preprocessing Script

**Files:**
- Create: `preprocess_raw_data.py`

- [ ] **Step 1: Write the preprocessing script**

```python
#!/usr/bin/env python3
"""Preprocess raw HDF5 data for ACT force-aware training.

Converts actions from diff format to next_qpos format, drops gripper dim,
time-aligns all signals to camera frame rate, and extracts additional
signals (qvel, filtered_force, ee_pos).
"""

import h5py
import numpy as np
import os
import argparse
from tqdm import tqdm


def find_nearest_idx(timestamps, target_time):
    """Find index of nearest timestamp to target_time."""
    return np.argmin(np.abs(timestamps - target_time))


def process_episode(raw_path, output_path):
    with h5py.File(raw_path, 'r') as raw:
        # Read all high-frequency signals (100Hz)
        qpos = raw['observations/qpos'][:]        # (N, 7)
        qvel = raw['observations/qvel'][:]        # (N, 7)
        force = raw['ee_state/filtered_force'][:] # (N, 3)
        ee_pos = raw['ee_state/pos'][:]           # (N, 3)
        time_local = raw['time_local'][:]          # (N,)

        # Read camera frames and timestamps (30Hz)
        cam0_images = raw['observations/images/cam0'][:]  # (M, H, W, 3)
        cam1_images = raw['observations/images/cam1'][:]  # (M, H, W, 3)
        cam0_time = raw['cam0_timestamps/time_device'][:]  # (M,)

        # Convert action from diff to next_qpos, drop gripper dim
        # raw action: (N, 8), action[t,:7] = qpos[t+1] - qpos[t], last dim = 0
        # new action: qpos[t+1] (next absolute qpos, 7-dim)
        n_frames = qpos.shape[0]
        action_next_qpos = qpos[1:]  # (N-1, 7), action at t is qpos at t+1

        # Align: for each camera frame, find nearest proprioceptive reading
        M = cam0_images.shape[0]
        aligned_qpos = np.zeros((M, 7), dtype=np.float32)
        aligned_qvel = np.zeros((M, 7), dtype=np.float32)
        aligned_force = np.zeros((M, 3), dtype=np.float32)
        aligned_ee = np.zeros((M, 3), dtype=np.float32)
        aligned_action = np.zeros((M, 7), dtype=np.float32)

        for i in range(M):
            t = cam0_time[i]
            idx = find_nearest_idx(time_local, t)
            idx = min(idx, n_frames - 2)  # ensure idx+1 exists for action
            aligned_qpos[i] = qpos[idx]
            aligned_qvel[i] = qvel[idx]
            aligned_force[i] = force[idx]
            aligned_ee[i] = ee_pos[idx]
            aligned_action[i] = action_next_qpos[idx]  # qpos[idx+1]

        # Write processed episode
        with h5py.File(output_path, 'w') as out:
            out.create_dataset('action', data=aligned_action)
            obs = out.create_group('observations')
            obs.create_dataset('qpos', data=aligned_qpos)
            obs.create_dataset('qvel', data=aligned_qvel)
            obs.create_dataset('force', data=aligned_force)
            obs.create_dataset('ee_pos', data=aligned_ee)
            imgs = obs.create_group('images')
            imgs.create_dataset('top', data=cam0_images)
            imgs.create_dataset('angle', data=cam1_images)
            out.attrs['sim'] = False

    return M


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', type=str,
                        default='/home/franka3/Projects/data/raw_data/pick_human_brain_slice_2026_05_21')
    parser.add_argument('--output_dir', type=str,
                        default='/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21')
    parser.add_argument('--num_episodes', type=int, default=198)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for ep in tqdm(range(args.num_episodes)):
        raw_path = os.path.join(args.raw_dir, f'episode_{ep}.hdf5')
        output_path = os.path.join(args.output_dir, f'episode_{ep}.hdf5')
        n_frames = process_episode(raw_path, output_path)
        tqdm.write(f'Episode {ep}: {n_frames} frames')

    print(f'Done. Processed {args.num_episodes} episodes to {args.output_dir}')


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Run preprocessing on first 3 episodes to verify**

Run: `cd /home/franka3/Projects/ACT && python preprocess_raw_data.py --num_episodes 3`
Expected: 3 episodes processed, each with varying frame counts

- [ ] **Step 3: Verify processed data structure**

Run: `python3 -c "
import h5py, numpy as np
f = h5py.File('/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21/episode_0.hdf5', 'r')
print('Keys:')
def show(name, obj):
    if not isinstance(obj, h5py.Group):
        print(f'  {name}: shape={obj.shape}, dtype={obj.dtype}')
f.visititems(show)
# Verify action format
a = f['action'][:]
q = f['observations/qpos'][:]
print(f'action[t] == qpos[t+1]? {np.allclose(a[:-1], q[1:], atol=1e-5)}')
f.close()
"`
Expected: all signals present, `action[t] == qpos[t+1]` is True

- [ ] **Step 4: Commit**

```bash
git add preprocess_raw_data.py
git commit -m "feat: add raw data preprocessing script for force-aware ACT"
```

---

### Task 2: Dataset Loading Updates

**Files:**
- Modify: `utils.py`

- [ ] **Step 1: Update `EpisodicDataset.__getitem__` to load new signals**

Replace the `__getitem__` method body. The current lines ~38-63:

```python
def __getitem__(self, index):
    sample_full_episode = False

    episode_id = self.episode_ids[index]
    dataset_path = os.path.join(self.dataset_dir, f'episode_{episode_id}.hdf5')
    with h5py.File(dataset_path, 'r') as root:
        is_sim = root.attrs['sim']
        original_action_shape = root['/action'].shape
        episode_len = original_action_shape[0]
        if sample_full_episode:
            start_ts = 0
        else:
            start_ts = np.random.choice(episode_len)

        qpos = root['/observations/qpos'][start_ts]
        qvel = root['/observations/qvel'][start_ts]
        force = root['/observations/force'][start_ts]
        ee_pos = root['/observations/ee_pos'][start_ts]
        image_dict = dict()
        for cam_name in self.camera_names:
            image_dict[cam_name] = root[f'/observations/images/{cam_name}'][start_ts]

        # get action: next_qpos format, sliced from start_ts
        action = root['/action'][start_ts:]
        force_seq = root['/observations/force'][start_ts:]
        qvel_seq = root['/observations/qvel'][start_ts:]
        ee_seq = root['/observations/ee_pos'][start_ts:]

    self.is_sim = is_sim

    all_cam_images = [image_dict[cam_name] for cam_name in self.camera_names]
    all_cam_images = np.stack(all_cam_images, axis=0)

    image_data = torch.from_numpy(all_cam_images)
    qpos_data = torch.from_numpy(qpos).float()
    qvel_data = torch.from_numpy(qvel).float()
    force_data = torch.from_numpy(force).float()
    ee_data = torch.from_numpy(ee_pos).float()
    action_data = torch.from_numpy(action).float()
    force_seq_data = torch.from_numpy(force_seq).float()
    qvel_seq_data = torch.from_numpy(qvel_seq).float()
    ee_seq_data = torch.from_numpy(ee_seq).float()

    # normalize
    image_data = torch.einsum('k h w c -> k c h w', image_data) / 255.0
    action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
    qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
    qvel_data = (qvel_data - self.norm_stats["qvel_mean"]) / self.norm_stats["qvel_std"]
    force_data = (force_data - self.norm_stats["force_mean"]) / self.norm_stats["force_std"]
    ee_data = (ee_data - self.norm_stats["ee_mean"]) / self.norm_stats["ee_std"]
    force_seq_data = (force_seq_data - self.norm_stats["force_mean"]) / self.norm_stats["force_std"]
    qvel_seq_data = (qvel_seq_data - self.norm_stats["qvel_mean"]) / self.norm_stats["qvel_std"]
    ee_seq_data = (ee_seq_data - self.norm_stats["ee_mean"]) / self.norm_stats["ee_std"]

    return image_data, qpos_data, qvel_data, force_data, ee_data, action_data, force_seq_data
```

- [ ] **Step 2: Update `get_norm_stats` for new signals**

Replace current function body (lines ~89-119):

```python
def get_norm_stats(dataset_dir, num_episodes):
    all_qpos_data = []
    all_action_data = []
    all_qvel_data = []
    all_force_data = []
    all_ee_data = []
    for episode_idx in range(num_episodes):
        dataset_path = os.path.join(dataset_dir, f'episode_{episode_idx}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            qpos = root['/observations/qpos'][()]
            action = root['/action'][()]
            qvel = root['/observations/qvel'][()]
            force = root['/observations/force'][()]
            ee_pos = root['/observations/ee_pos'][()]
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))
        all_qvel_data.append(torch.from_numpy(qvel))
        all_force_data.append(torch.from_numpy(force))
        all_ee_data.append(torch.from_numpy(ee_pos))

    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    all_action_data = torch.cat(all_action_data, dim=0)
    all_qvel_data = torch.cat(all_qvel_data, dim=0)
    all_force_data = torch.cat(all_force_data, dim=0)
    all_ee_data = torch.cat(all_ee_data, dim=0)

    def compute_stats(data, name):
        mean = data.mean(dim=0, keepdim=True)
        std = data.std(dim=0, keepdim=True)
        std = torch.clip(std, 1e-2, np.inf)
        return mean, std

    action_mean, action_std = compute_stats(all_action_data, 'action')
    qpos_mean, qpos_std = compute_stats(all_qpos_data, 'qpos')
    qvel_mean, qvel_std = compute_stats(all_qvel_data, 'qvel')
    force_mean, force_std = compute_stats(all_force_data, 'force')
    ee_mean, ee_std = compute_stats(all_ee_data, 'ee')

    stats = {
        "action_mean": action_mean.numpy().squeeze(),
        "action_std": action_std.numpy().squeeze(),
        "qpos_mean": qpos_mean.numpy().squeeze(),
        "qpos_std": qpos_std.numpy().squeeze(),
        "qvel_mean": qvel_mean.numpy().squeeze(),
        "qvel_std": qvel_std.numpy().squeeze(),
        "force_mean": force_mean.numpy().squeeze(),
        "force_std": force_std.numpy().squeeze(),
        "ee_mean": ee_mean.numpy().squeeze(),
        "ee_std": ee_std.numpy().squeeze(),
        "example_qpos": qpos,
    }
    return stats
```

- [ ] **Step 3: Update `pad_collate`**

Replace current function body (lines ~66-86):

```python
def pad_collate(batch):
    """
    batch is a list of tuples: (image_data, qpos_data, qvel_data, force_data, ee_data, action_data, force_seq_data)
    """
    images = [item[0] for item in batch]
    qpos = [item[1] for item in batch]
    qvel = [item[2] for item in batch]
    force = [item[3] for item in batch]
    ee = [item[4] for item in batch]
    actions = [item[5] for item in batch]
    force_seqs = [item[6] for item in batch]

    images = torch.stack(images, dim=0)
    qpos = torch.stack(qpos, dim=0)
    qvel = torch.stack(qvel, dim=0)
    force = torch.stack(force, dim=0)
    ee = torch.stack(ee, dim=0)

    actions_padded = pad_sequence(actions, batch_first=True, padding_value=0.0)
    force_seqs_padded = pad_sequence(force_seqs, batch_first=True, padding_value=0.0)

    is_pad = torch.ones(actions_padded.shape[:2], dtype=torch.bool)
    for i, a in enumerate(actions):
        is_pad[i, :len(a)] = False

    return images, qpos, qvel, force, ee, actions_padded, force_seqs_padded, is_pad
```

- [ ] **Step 4: Commit**

```bash
git add utils.py
git commit -m "feat: add qvel, force, ee_pos loading to dataset and collation"
```

---

### Task 3: Model Architecture Updates

**Files:**
- Modify: `detr/models/detr_vae.py`

- [ ] **Step 1: Update `DETRVAE.__init__`**

Replace the `__init__` method (lines ~36-81). The key changes are:
- Add projection layers for qvel, force, ee_pos, contact
- Add force predictor MLP
- Add contact threshold parameter
- Update `additional_pos_embed` from 2 to 6
- Update `input_proj_robot_state` name to `input_proj_qpos`

```python
class DETRVAE(nn.Module):
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names, contact_threshold=0.0):
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.encoder = encoder
        self.contact_threshold = contact_threshold
        hidden_dim = transformer.d_model
        self.action_head = nn.Linear(hidden_dim, state_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_qpos = nn.Linear(7, hidden_dim)
            self.input_proj_qvel = nn.Linear(7, hidden_dim)
            self.input_proj_force = nn.Linear(3, hidden_dim)
            self.input_proj_ee = nn.Linear(3, hidden_dim)
            self.contact_proj = nn.Linear(1, hidden_dim)
        else:
            self.input_proj_qpos = nn.Linear(7, hidden_dim)
            self.input_proj_qvel = nn.Linear(7, hidden_dim)
            self.input_proj_force = nn.Linear(3, hidden_dim)
            self.input_proj_ee = nn.Linear(3, hidden_dim)
            self.contact_proj = nn.Linear(1, hidden_dim)
            self.input_proj_env_state = nn.Linear(7, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # CVAE encoder parameters
        self.latent_dim = 32
        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.encoder_action_proj = nn.Linear(state_dim, hidden_dim)
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim * 2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim))

        # CVAE decoder parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim)
        # 6 additional tokens: latent, qpos, qvel, force, ee, contact
        self.additional_pos_embed = nn.Embedding(6, hidden_dim)

        # Force prediction auxiliary head
        self.force_predictor = nn.Sequential(
            nn.Linear(self.latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_queries * 3),
        )
```

- [ ] **Step 2: Update `DETRVAE.forward`**

Replace the forward method. Key changes:
- Accept qvel, force, ee_pos, force_seq as new arguments
- Compute contact indicator from force norm
- Compute force prediction loss from latent
- Add new tokens to transformer input

```python
def forward(self, qpos, qvel, force, ee_pos, image, env_state, actions=None, is_pad=None, force_seq=None):
    """
    qpos: (bs, 7)
    qvel: (bs, 7)
    force: (bs, 3)   -- current force reading for contact indicator
    ee_pos: (bs, 3)
    image: (bs, num_cam, c, h, w)
    env_state: None
    actions: (bs, seq, 7)
    force_seq: (bs, seq, 3)  -- force sequence aligned with actions
    """
    is_training = actions is not None
    bs, _ = qpos.shape

    # --- CVAE Encoder: obtain latent z from action sequence ---
    if is_training:
        action_embed = self.encoder_action_proj(actions)  # (bs, seq, hidden_dim)
        qpos_embed_enc = self.encoder_joint_proj(qpos)   # (bs, hidden_dim)
        qpos_embed_enc = torch.unsqueeze(qpos_embed_enc, axis=1)  # (bs, 1, hidden_dim)
        cls_embed = self.cls_embed.weight  # (1, hidden_dim)
        cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1)  # (bs, 1, hidden_dim)
        encoder_input = torch.cat([cls_embed, qpos_embed_enc, action_embed], axis=1)
        encoder_input = encoder_input.permute(1, 0, 2)  # (seq+2, bs, hidden_dim)
        cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device)
        is_pad_full = torch.cat([cls_joint_is_pad, is_pad], axis=1)
        pos_embed = self.pos_table.clone().detach()
        pos_embed = pos_embed.permute(1, 0, 2)
        encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad_full)
        encoder_output = encoder_output[0]  # take cls output
        latent_info = self.latent_proj(encoder_output)
        mu = latent_info[:, :self.latent_dim]
        logvar = latent_info[:, self.latent_dim:]
        latent_sample = reparametrize(mu, logvar)
        latent_input = self.latent_out_proj(latent_sample)

        # Force prediction auxiliary loss
        force_pred = self.force_predictor(latent_sample)  # (bs, num_queries * 3)
        force_pred = force_pred.view(bs, self.num_queries, 3)
        force_seq_trunc = force_seq[:, :self.num_queries]  # (bs, num_queries, 3)
    else:
        mu = logvar = None
        force_pred = None
        latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
        latent_input = self.latent_out_proj(latent_sample)

    # --- Contact indicator from current force ---
    force_norm = torch.norm(force, dim=-1)  # (bs,)
    is_contact = (force_norm > self.contact_threshold).float()  # (bs,)
    contact_embed = self.contact_proj(is_contact.unsqueeze(-1))  # (bs, hidden_dim)

    # --- Project all proprioceptive signals ---
    qpos_proj = self.input_proj_qpos(qpos)    # (bs, hidden_dim)
    qvel_proj = self.input_proj_qvel(qvel)    # (bs, hidden_dim)
    force_proj = self.input_proj_force(force)  # (bs, hidden_dim)
    ee_proj = self.input_proj_ee(ee_pos)       # (bs, hidden_dim)

    if self.backbones is not None:
        all_cam_features = []
        all_cam_pos = []
        for cam_id, cam_name in enumerate(self.camera_names):
            features, pos = self.backbones[cam_id](image[:, cam_id])
            features = features[0]
            pos = pos[0]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)

        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)

        addition_input = torch.stack([
            latent_input, qpos_proj, qvel_proj, force_proj, ee_proj, contact_embed
        ], axis=0)  # (6, bs, hidden_dim)

        hs = self.transformer(
            src, None, self.query_embed.weight, pos,
            addition_input, self.additional_pos_embed.weight
        )[0]
    else:
        qpos_enc = self.input_proj_qpos(qpos)
        env_state_enc = self.input_proj_env_state(env_state)
        transformer_input = torch.cat([qpos_enc, env_state_enc], axis=1)
        hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[0]

    a_hat = self.action_head(hs)
    is_pad_hat = self.is_pad_head(hs)
    return a_hat, is_pad_hat, [mu, logvar], force_pred
```

- [ ] **Step 3: Update `Transformer.forward` to accept `addition_input` directly**

In `detr/models/transformer.py`, the current `forward` method builds `addition_input` from `latent_input` + `proprio_input`. Now the caller pre-builds it. Replace the forward method's image-path branch (lines ~49-63):

```python
def forward(self, src, mask, query_embed, pos_embed, addition_input=None, additional_pos_embed=None):
    if len(src.shape) == 4:
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1).repeat(1, bs, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)

        if addition_input is not None and additional_pos_embed is not None:
            additional_pos = additional_pos_embed.unsqueeze(1).repeat(1, bs, 1)
            pos_embed = torch.cat([additional_pos, pos_embed], axis=0)
            src = torch.cat([addition_input, src], axis=0)
    else:
        assert len(src.shape) == 3
        bs, hw, c = src.shape
        src = src.permute(1, 0, 2)
        pos_embed = pos_embed.unsqueeze(1).repeat(1, bs, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)

    tgt = torch.zeros_like(query_embed)
    memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
    hs = self.decoder(tgt, memory, memory_key_padding_mask=mask,
                      pos=pos_embed, query_pos=query_embed)
    hs = hs.transpose(1, 2)
    return hs
```

- [ ] **Step 4: Update `build` function to pass contact_threshold**

In `build()` (lines ~234-264), add `contact_threshold` to the model constructor call:

```python
def build(args):
    state_dim = 7
    backbones = []
    for _ in args.camera_names:
        backbone = build_backbone(args)
        backbones.append(backbone)

    transformer = build_transformer(args)
    encoder = build_encoder(args)

    contact_threshold = getattr(args, 'contact_threshold', 0.0)

    model = DETRVAE(
        backbones,
        transformer,
        encoder,
        state_dim=state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        contact_threshold=contact_threshold,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model
```

- [ ] **Step 5: Commit**

```bash
git add detr/models/detr_vae.py detr/models/transformer.py
git commit -m "feat: extend DETRVAE with force/qvel/ee inputs, contact indicator, force predictor"
```

---

### Task 4: Policy Updates

**Files:**
- Modify: `policy.py`

- [ ] **Step 1: Update `ACTPolicy.__call__`**

Replace the `__call__` method (lines ~19-39). Note: drop the commented-out L2-loss version.

```python
class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        print(args_override)
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.force_weight = args_override.get('force_weight', 0.01)
        print(f'KL Weight {self.kl_weight}, Force Weight {self.force_weight}')

    def __call__(self, qpos, qvel, force, ee_pos, image, actions=None, is_pad=None, force_seq=None):
        env_state = None
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None:  # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]
            force_seq = force_seq[:, :self.model.num_queries]

            a_hat, is_pad_hat, (mu, logvar), force_pred = self.model(
                qpos, qvel, force, ee_pos, image, env_state, actions, is_pad, force_seq
            )
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['force'] = F.mse_loss(force_pred, force_seq)
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight + loss_dict['force'] * self.force_weight
            return loss_dict
        else:  # inference time
            a_hat, _, (_, _), _ = self.model(
                qpos, qvel, force, ee_pos, image, env_state
            )
            return a_hat

    def configure_optimizers(self):
        return self.optimizer
```

Also remove the large commented-out block (lines ~44-81) and the commented-out `env_state` commented code class variant — keep only the active `ACTPolicy` class and `CNNMLPPolicy` class.

- [ ] **Step 2: Commit**

```bash
git add policy.py
git commit -m "feat: update ACTPolicy for force/qvel/ee inputs and force auxiliary loss"
```

---

### Task 5: Training & Eval Loop Updates

**Files:**
- Modify: `imitate_episodes.py`

- [ ] **Step 1: Update `forward_pass`**

Replace the function body (lines ~330-333):

```python
def forward_pass(data, policy):
    image_data, qpos_data, qvel_data, force_data, ee_data, action_data, force_seq_data, is_pad = data
    image_data = image_data.cuda()
    qpos_data = qpos_data.cuda()
    qvel_data = qvel_data.cuda()
    force_data = force_data.cuda()
    ee_data = ee_data.cuda()
    action_data = action_data.cuda()
    force_seq_data = force_seq_data.cuda()
    is_pad = is_pad.cuda()
    return policy(qpos_data, qvel_data, force_data, ee_data, image_data, action_data, is_pad, force_seq_data)
```

- [ ] **Step 2: Update `eval_bc` to provide new observations**

In `eval_bc`, update the inference call. Replace lines ~253-255 (the policy query section):

```python
# Inside eval_bc, under "### query policy" (around line 253-267):
# Replace the ACT policy query block:
if config['policy_class'] == "ACT":
    # Get additional observations
    qvel_numpy = np.array(obs.get('qvel', np.zeros(7)))
    force_numpy = np.array(obs.get('force', np.zeros(3)))
    ee_numpy = np.array(obs.get('ee_pos', np.zeros(3)))

    qvel_t = (torch.from_numpy(qvel_numpy).float().cuda().unsqueeze(0) - 
              torch.from_numpy(stats.get('qvel_mean', np.zeros(7))).float().cuda()) / \
              torch.from_numpy(stats.get('qvel_std', np.ones(7))).float().cuda()
    force_t = (torch.from_numpy(force_numpy).float().cuda().unsqueeze(0) - 
               torch.from_numpy(stats.get('force_mean', np.zeros(3))).float().cuda()) / \
               torch.from_numpy(stats.get('force_std', np.ones(3))).float().cuda()
    ee_t = (torch.from_numpy(ee_numpy).float().cuda().unsqueeze(0) - 
            torch.from_numpy(stats.get('ee_mean', np.zeros(3))).float().cuda()) / \
            torch.from_numpy(stats.get('ee_std', np.ones(3))).float().cuda()

    if t % query_frequency == 0:
        all_actions = policy(qpos, qvel_t, force_t, ee_t, curr_image)
    if temporal_agg:
        # ... (existing temporal aggregation code unchanged)
```

- [ ] **Step 3: Update `train_bc` to track force_loss**

In `train_bc`, the validation and training epoch summary printing already uses `epoch_summary.items()`, so `force` loss will appear automatically. No additional changes needed beyond what's in Task 5.1.

- [ ] **Step 4: Add `force_weight` and `contact_threshold` to `policy_config` and `config` dict**

In `main()` (around line ~60-92), add the new parameters:

```python
# In the ACT policy_config block (after existing entries):
policy_config = {'lr': args['lr'],
                 'num_queries': args['chunk_size'],
                 'kl_weight': args['kl_weight'],
                 'hidden_dim': args['hidden_dim'],
                 'dim_feedforward': args['dim_feedforward'],
                 'lr_backbone': lr_backbone,
                 'backbone': backbone,
                 'enc_layers': enc_layers,
                 'dec_layers': dec_layers,
                 'nheads': nheads,
                 'camera_names': camera_names,
                 'force_weight': getattr(args, 'force_weight', 0.01),
                 'contact_threshold': getattr(args, 'contact_threshold', 0.0),
                 }
```

Add argparse arguments:

```python
# After existing ACT-specific arguments (~line 452):
parser.add_argument('--force_weight', action='store', type=float, help='Force prediction auxiliary loss weight', required=False, default=0.01)
parser.add_argument('--contact_threshold', action='store', type=float, help='Contact detection force threshold', required=False, default=0.0)
```

- [ ] **Step 5: Update `stats` usage in `eval_bc` pre_process**

In `eval_bc` (line ~181), extend pre_process to handle all signals. Replace:

```python
pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
```

With a helper function:

```python
def pre_process_signal(value, mean_key, std_key):
    mean = stats.get(mean_key)
    std = stats.get(std_key)
    if mean is None or std is None:
        return value
    return (value - mean) / std
```

And update usage where qpos is preprocessed.

- [ ] **Step 6: Commit**

```bash
git add imitate_episodes.py
git commit -m "feat: update training/eval loop for force-aware ACT inputs"
```

---

### Task 6: Configuration

**Files:**
- Modify: `real_constants.py`

- [ ] **Step 1: Add new task config**

After the existing `pick_brain_with_force_new_actions_roi_mask` entry (line ~63), add:

```python
    'pick_brain_force_aware': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21',
        'num_episodes': 198,
        'episode_len': 2000,
        'camera_names': ['top', 'angle']
    },
```

- [ ] **Step 2: Commit**

```bash
git add real_constants.py
git commit -m "feat: add pick_brain_force_aware task config"
```

---

### Task 7: Run Full Preprocessing

**Files:**
- Run: `preprocess_raw_data.py`

- [ ] **Step 1: Run preprocessing on all 198 episodes**

Run: `cd /home/franka3/Projects/ACT && python preprocess_raw_data.py --num_episodes 198`

- [ ] **Step 2: Verify episode counts and compute contact_threshold**

Run:
```bash
python3 -c "
import h5py, numpy as np, os

data_dir = '/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21'
episodes = sorted([f for f in os.listdir(data_dir) if f.endswith('.hdf5')])
print(f'Total episodes: {len(episodes)}')

all_forces = []
for ep in episodes[:10]:
    with h5py.File(os.path.join(data_dir, ep), 'r') as f:
        force = f['observations/force'][:]
        all_forces.append(force)

all_forces = np.concatenate(all_forces, axis=0)
force_norms = np.linalg.norm(all_forces, axis=-1)
print(f'Force norm stats: min={force_norms.min():.4f}, median={np.median(force_norms):.4f}, max={force_norms.max():.4f}, mean={force_norms.mean():.4f}')
print(f'Suggested contact_threshold: {np.median(force_norms):.6f}')
"
```
Expected: 198 episodes, force norm median printed (use this as `contact_threshold`)

- [ ] **Step 3: Commit (tracking processed data stats)**

```bash
git add -f preprocess_raw_data.py
git commit -m "chore: record preprocessing run details" --allow-empty
```

---

### Task 8: Verify Training Starts

- [ ] **Step 1: Dry-run training for 2 epochs to verify pipeline**

Run:
```bash
cd /home/franka3/Projects/ACT && python imitate_episodes.py \
  --task_name pick_brain_force_aware \
  --ckpt_dir /tmp/act_force_test \
  --policy_class ACT \
  --batch_size 8 \
  --seed 0 \
  --num_epochs 2 \
  --lr 1e-4 \
  --kl_weight 10 \
  --chunk_size 100 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --force_weight 0.01 \
  --contact_threshold THRESHOLD_FROM_TASK7
```
Expected: Training starts, prints "number of parameters", epoch 0 val loss and train loss printed, no CUDA errors

- [ ] **Step 2: If training succeeds, clean up test checkpoint**

```bash
rm -rf /tmp/act_force_test
```

- [ ] **Step 3: Commit any final fixes**

```bash
git status
# If any files changed during debugging, commit them
```
