import numpy as np
import torch
import os
import json
import h5py
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import IPython
e = IPython.embed

STATE_DIMS = {
    "qpos": 7,
    "qvel": 7,
    "force": 3,
    "ee_pos": 3,
}


def normalize_roi_state_keys(roi_state_key):
    if roi_state_key is None:
        return []
    if isinstance(roi_state_key, str):
        return [roi_state_key]
    keys = list(roi_state_key)
    if not keys or not all(isinstance(key, str) for key in keys):
        raise ValueError("roi_state_key must be a path or a non-empty list of paths")
    return keys


def normalize_state_keys(state_keys):
    if state_keys is None:
        return []
    if isinstance(state_keys, str):
        state_keys = [key.strip() for key in state_keys.split(",") if key.strip()]
    keys = list(state_keys)
    if not keys:
        return []
    unknown = [key for key in keys if key not in STATE_DIMS]
    if unknown:
        raise ValueError(f"unsupported state_keys: {unknown}")
    return keys


def default_force_config(force_config=None):
    cfg = dict(force_config or {})
    cfg.setdefault("mode", "filtered_tare")
    cfg.setdefault("filter_alpha", 0.3)
    cfg.setdefault("tare_window", 10)
    cfg.setdefault("contact_threshold", 1.0)
    return cfg


def preprocess_force_series(force, force_config=None):
    cfg = default_force_config(force_config)
    force = np.asarray(force, dtype=np.float32)
    mode = str(cfg.get("mode", "filtered_tare"))
    if mode == "raw":
        adjusted = force.copy()
    else:
        tare_window = max(1, int(cfg.get("tare_window", 10)))
        tare = np.median(force[:tare_window], axis=0).astype(np.float32)
        adjusted = (force - tare).astype(np.float32)
        if mode == "tare":
            return adjusted
        if mode not in {"filtered_tare", "filtered"}:
            raise ValueError(f"unsupported force preprocessing mode: {mode}")

    if mode in {"filtered_tare", "filtered"}:
        alpha = float(cfg.get("filter_alpha", 0.3))
        alpha = min(1.0, max(0.0, alpha))
        filtered = np.zeros_like(adjusted, dtype=np.float32)
        if len(filtered) > 0:
            filtered[0] = adjusted[0]
            for idx in range(1, len(filtered)):
                filtered[idx] = alpha * adjusted[idx] + (1.0 - alpha) * filtered[idx - 1]
        return filtered
    return adjusted


def build_state_array(root, state_keys, force_config=None):
    state_keys = normalize_state_keys(state_keys)
    if not state_keys:
        return root["/observations/qpos"][()].astype(np.float32)
    streams = []
    force_stream = None
    for key in state_keys:
        if key == "force":
            if force_stream is None:
                force_stream = preprocess_force_series(
                    root["/observations/force"][()], force_config=force_config
                )
            streams.append(force_stream)
        else:
            streams.append(root[f"/observations/{key}"][()].astype(np.float32))
    length = min(stream.shape[0] for stream in streams)
    return np.concatenate([stream[:length] for stream in streams], axis=-1).astype(np.float32)


def build_force_contact_targets(root, start_ts, is_sim, force_config=None):
    force = preprocess_force_series(root["/observations/force"][()], force_config=force_config)
    action_start = start_ts if is_sim else max(0, start_ts - 1)
    force_targets = force[action_start:].astype(np.float32)
    threshold = float(default_force_config(force_config).get("contact_threshold", 1.0))
    contact_targets = (
        np.linalg.norm(force_targets, axis=-1, keepdims=True) >= threshold
    ).astype(np.float32)
    return force_targets, contact_targets


class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        episode_ids,
        dataset_dir,
        camera_names,
        norm_stats,
        roi_state_key=None,
        state_keys=None,
        force_config=None,
    ):
        super(EpisodicDataset).__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.roi_state_key = roi_state_key
        self.roi_state_keys = normalize_roi_state_keys(roi_state_key)
        self.state_keys = normalize_state_keys(state_keys)
        self.force_config = default_force_config(force_config)
        self.is_sim = None
        self.__getitem__(0)

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, index):
        sample_full_episode = False

        episode_id = self.episode_ids[index]
        dataset_path = os.path.join(self.dataset_dir, f'episode_{episode_id}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            is_sim = root.attrs['sim']
            original_action_shape = root['/action'].shape
            observation_lengths = [
                original_action_shape[0],
                root['/observations/qpos'].shape[0],
            ]
            for state_key in self.state_keys:
                observation_lengths.append(root[f'/observations/{state_key}'].shape[0])
            observation_lengths.extend(
                root[f'/observations/images/{cam_name}'].shape[0]
                for cam_name in self.camera_names
            )
            observation_lengths.extend(
                root[state_key].shape[0] for state_key in self.roi_state_keys
            )
            episode_len = min(observation_lengths)
            if episode_len <= 0:
                raise ValueError(f"episode_{episode_id} has an empty required stream")
            if sample_full_episode:
                start_ts = 0
            else:
                start_ts = np.random.choice(episode_len)
            
            qpos = root['/observations/qpos'][start_ts]
            state = None
            if self.state_keys:
                state = build_state_array(
                    root, self.state_keys, force_config=self.force_config
                )[start_ts]
            roi_state = None
            if self.roi_state_keys:
                roi_state = np.concatenate(
                    [root[state_key][start_ts] for state_key in self.roi_state_keys],
                    axis=-1,
                )
            image_dict = dict()
            for cam_name in self.camera_names:
                image_dict[cam_name] = root[f'/observations/images/{cam_name}'][start_ts]
            
            # 🌟 严格还原原版 ACT 数据切片：拿走从当前步到本条轨迹结尾的所有 action
            if is_sim:
                action = root['/action'][start_ts:]
            else:
                action = root['/action'][max(0, start_ts - 1):]
            force_targets = contact_targets = None
            if self.state_keys and "force" in self.state_keys:
                force_targets, contact_targets = build_force_contact_targets(
                    root, start_ts, is_sim, force_config=self.force_config
                )

        self.is_sim = is_sim

        # 图像与机械臂当前状态正常进行归一化
        all_cam_images = [image_dict[cam_name] for cam_name in self.camera_names]
        all_cam_images = np.stack(all_cam_images, axis=0)

        image_data = torch.from_numpy(all_cam_images)
        qpos_data = torch.from_numpy(state if state is not None else qpos).float()
        action_data = torch.from_numpy(action).float() # 🌟 注意：这里是纯粹的变长 action，不带任何 np.zeros 填充！
        roi_state_data = torch.from_numpy(roi_state).float() if roi_state is not None else None
        force_target_data = (
            torch.from_numpy(force_targets).float() if force_targets is not None else None
        )
        contact_target_data = (
            torch.from_numpy(contact_targets).float() if contact_targets is not None else None
        )

        # 换轴与归一化
        image_data = torch.einsum('k h w c -> k c h w', image_data) / 255.0
        action_mean = torch.as_tensor(self.norm_stats["action_mean"])
        action_std = torch.as_tensor(self.norm_stats["action_std"])
        if self.state_keys:
            qpos_mean = torch.as_tensor(self.norm_stats["state_mean"])
            qpos_std = torch.as_tensor(self.norm_stats["state_std"])
        else:
            qpos_mean = torch.as_tensor(self.norm_stats["qpos_mean"])
            qpos_std = torch.as_tensor(self.norm_stats["qpos_std"])
        action_data = (action_data - action_mean) / action_std
        qpos_data = (qpos_data - qpos_mean) / qpos_std
        if force_target_data is not None:
            force_mean = torch.as_tensor(self.norm_stats["force_mean"])
            force_std = torch.as_tensor(self.norm_stats["force_std"])
            force_target_data = (force_target_data - force_mean) / force_std

        if roi_state_data is None:
            if force_target_data is not None:
                return image_data, qpos_data, action_data, force_target_data, contact_target_data
            return image_data, qpos_data, action_data

        roi_state_mean = torch.as_tensor(self.norm_stats["roi_state_mean"])
        roi_state_std = torch.as_tensor(self.norm_stats["roi_state_std"])
        roi_state_data = (roi_state_data - roi_state_mean) / roi_state_std
        if force_target_data is not None:
            return (
                image_data,
                qpos_data,
                roi_state_data,
                action_data,
                force_target_data,
                contact_target_data,
            )
        return image_data, qpos_data, roi_state_data, action_data

def pad_collate(batch):
    """
    batch 是一个 list，每个元素是 __getitem__ 返回的 (image_data, qpos_data, action_data)
    """
    sample_len = len(batch[0])
    sample_lengths = {len(item) for item in batch}
    if not sample_lengths.issubset({3, 4, 5, 6}) or len(sample_lengths) != 1:
        raise ValueError("batch must contain only one sample type")
    has_roi_state = sample_len in {4, 6}
    has_force_targets = sample_len in {5, 6}

    images = [item[0] for item in batch]
    qpos = [item[1] for item in batch]
    if has_roi_state:
        roi_states = [item[2] for item in batch]
        actions = [item[3] for item in batch]
        force_offset = 4
    else:
        roi_states = None
        actions = [item[2] for item in batch]
        force_offset = 3
    force_targets = [item[force_offset] for item in batch] if has_force_targets else None
    contact_targets = [item[force_offset + 1] for item in batch] if has_force_targets else None

    # Stack 固定的图像和 qpos
    images = torch.stack(images, dim=0)
    qpos = torch.stack(qpos, dim=0)

    # 🌟 动态寻找当前 batch 里最长的那个 action_len 作为标准，自动用 0.0 补齐
    actions_padded = pad_sequence(actions, batch_first=True, padding_value=0.0)

    # 🌟 动态生成原版模型训练极其需要的时序注意力掩码 is_pad
    is_pad = torch.ones(actions_padded.shape[:2], dtype=torch.bool) # 先全填 True
    for i, a in enumerate(actions):
        is_pad[i, :len(a)] = False # 真实动作部分改成 False

    if force_targets is not None:
        force_padded = pad_sequence(force_targets, batch_first=True, padding_value=0.0)
        contact_padded = pad_sequence(contact_targets, batch_first=True, padding_value=0.0)
        if force_padded.shape[1] < actions_padded.shape[1]:
            pad_len = actions_padded.shape[1] - force_padded.shape[1]
            force_padded = torch.nn.functional.pad(force_padded, (0, 0, 0, pad_len))
            contact_padded = torch.nn.functional.pad(contact_padded, (0, 0, 0, pad_len))
        force_padded = force_padded[:, :actions_padded.shape[1]]
        contact_padded = contact_padded[:, :actions_padded.shape[1]]
        if has_roi_state:
            return (
                images,
                qpos,
                torch.stack(roi_states, dim=0),
                actions_padded,
                is_pad,
                force_padded,
                contact_padded,
            )
        return images, qpos, actions_padded, is_pad, force_padded, contact_padded
    if has_roi_state:
        return images, qpos, torch.stack(roi_states, dim=0), actions_padded, is_pad
    return images, qpos, actions_padded, is_pad


def get_norm_stats(
    dataset_dir,
    num_episodes,
    roi_state_key=None,
    state_keys=None,
    force_config=None,
):
    roi_state_keys = normalize_roi_state_keys(roi_state_key)
    state_keys = normalize_state_keys(state_keys)
    force_config = default_force_config(force_config)
    all_qpos_data = []
    all_action_data = []
    all_roi_state_data = []
    all_state_data = []
    all_force_data = []
    for episode_idx in range(num_episodes):
        dataset_path = os.path.join(dataset_dir, f'episode_{episode_idx}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            qpos = root['/observations/qpos'][()]
            action = root['/action'][()]
            state = None
            if state_keys:
                state = build_state_array(root, state_keys, force_config=force_config)
            force_data = None
            if state_keys and "force" in state_keys:
                force_data = preprocess_force_series(
                    root['/observations/force'][()], force_config=force_config
                )
            roi_state = None
            if roi_state_keys:
                roi_length = min(root[state_key].shape[0] for state_key in roi_state_keys)
                roi_state = np.concatenate(
                    [root[state_key][:roi_length] for state_key in roi_state_keys],
                    axis=-1,
                )
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))
        if state is not None:
            all_state_data.append(torch.from_numpy(state))
        if force_data is not None:
            all_force_data.append(torch.from_numpy(force_data))
        if roi_state is not None:
            all_roi_state_data.append(torch.from_numpy(roi_state))
        
    # 🌟 串联所有变长数据，优雅计算整体统计量
    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    all_action_data = torch.cat(all_action_data, dim=0)

    action_mean = all_action_data.mean(dim=0, keepdim=True)
    action_std = all_action_data.std(dim=0, keepdim=True)
    action_std = torch.clip(action_std, 1e-2, np.inf)

    qpos_mean = all_qpos_data.mean(dim=0, keepdim=True)
    qpos_std = all_qpos_data.std(dim=0, keepdim=True)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf)

    stats = {
        "action_mean": action_mean.numpy().squeeze(), 
        "action_std": action_std.numpy().squeeze(),
        "qpos_mean": qpos_mean.numpy().squeeze(), 
        "qpos_std": qpos_std.numpy().squeeze(),
        "example_qpos": qpos
    }
    if roi_state_keys:
        all_roi_state_data = torch.cat(all_roi_state_data, dim=0)
        roi_state_mean = all_roi_state_data.mean(dim=0, keepdim=True)
        roi_state_std = torch.clip(
            all_roi_state_data.std(dim=0, keepdim=True),
            1e-2,
            np.inf,
        )
        stats["roi_state_mean"] = roi_state_mean.numpy().squeeze()
        stats["roi_state_std"] = roi_state_std.numpy().squeeze()
    if state_keys:
        all_state_data = torch.cat(all_state_data, dim=0)
        state_mean = all_state_data.mean(dim=0, keepdim=True)
        state_std = torch.clip(all_state_data.std(dim=0, keepdim=True), 1e-2, np.inf)
        stats["state_mean"] = state_mean.numpy().squeeze()
        stats["state_std"] = state_std.numpy().squeeze()
        stats["state_keys"] = state_keys
        stats["force_config"] = force_config
    if all_force_data:
        all_force_data = torch.cat(all_force_data, dim=0)
        force_mean = all_force_data.mean(dim=0, keepdim=True)
        force_std = torch.clip(all_force_data.std(dim=0, keepdim=True), 1e-2, np.inf)
        stats["force_mean"] = force_mean.numpy().squeeze()
        stats["force_std"] = force_std.numpy().squeeze()
    return stats


def load_data(
    dataset_dir,
    num_episodes,
    camera_names,
    batch_size_train,
    batch_size_val,
    roi_state_key=None,
    state_keys=None,
    force_config=None,
    split_seed=0,
    split_path=None,
):
    print(f'\nData from: {dataset_dir}\n')
    train_ratio = 0.8
    if split_path and os.path.exists(split_path):
        with open(split_path, 'r') as split_file:
            split = json.load(split_file)
        train_indices = np.asarray(split['train_episode_ids'], dtype=np.int64)
        val_indices = np.asarray(split['val_episode_ids'], dtype=np.int64)
    else:
        shuffled_indices = np.random.RandomState(split_seed).permutation(num_episodes)
        train_indices = shuffled_indices[:int(train_ratio * num_episodes)]
        val_indices = shuffled_indices[int(train_ratio * num_episodes):]
        if split_path:
            os.makedirs(os.path.dirname(os.path.abspath(split_path)), exist_ok=True)
            split = {
                'num_episodes': num_episodes,
                'split_seed': split_seed,
                'train_episode_ids': train_indices.tolist(),
                'val_episode_ids': val_indices.tolist(),
            }
            temp_path = f'{split_path}.tmp.{os.getpid()}'
            with open(temp_path, 'w') as split_file:
                json.dump(split, split_file, indent=2, sort_keys=True)
            os.replace(temp_path, split_path)

    combined_indices = np.concatenate([train_indices, val_indices])
    if (
        len(combined_indices) != num_episodes
        or len(np.unique(combined_indices)) != num_episodes
        or set(combined_indices.tolist()) != set(range(num_episodes))
    ):
        raise ValueError("train/val split must partition all episode IDs exactly once")

    norm_stats = get_norm_stats(
        dataset_dir,
        num_episodes,
        roi_state_key=roi_state_key,
        state_keys=state_keys,
        force_config=force_config,
    )
    norm_stats["train_episode_ids"] = train_indices
    norm_stats["val_episode_ids"] = val_indices

    train_dataset = EpisodicDataset(
        train_indices,
        dataset_dir,
        camera_names,
        norm_stats,
        roi_state_key=roi_state_key,
        state_keys=state_keys,
        force_config=force_config,
    )
    val_dataset = EpisodicDataset(
        val_indices,
        dataset_dir,
        camera_names,
        norm_stats,
        roi_state_key=roi_state_key,
        state_keys=state_keys,
        force_config=force_config,
    )
    
    # 🌟 在这里将自定义的 collate_fn 挂载进去，彻底放开变长序列训练限制！
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, 
                                  pin_memory=True, num_workers=1, prefetch_factor=1,
                                  collate_fn=pad_collate) # 👈 加在这里
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=True, 
                                pin_memory=True, num_workers=1, prefetch_factor=1,
                                collate_fn=pad_collate) # 👈 加在这里

    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim


### env utils

def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])

def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose

### helper functions

def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result

def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
