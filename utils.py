import numpy as np
import torch
import os
import h5py
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import IPython
e = IPython.embed

class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats):
        super(EpisodicDataset).__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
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

            # 🌟 严格还原原版 ACT 数据切片：拿走从当前步到本条轨迹结尾的所有 action
            if is_sim:
                action = root['/action'][start_ts:]
                force_seq = root['/observations/force'][start_ts:]
            else:
                action = root['/action'][max(0, start_ts - 1):]
                force_seq = root['/observations/force'][max(0, start_ts - 1):]

        self.is_sim = is_sim

        # 图像与机械臂当前状态正常进行归一化
        all_cam_images = [image_dict[cam_name] for cam_name in self.camera_names]
        all_cam_images = np.stack(all_cam_images, axis=0)

        image_data = torch.from_numpy(all_cam_images)
        qpos_data = torch.from_numpy(qpos).float()
        qvel_data = torch.from_numpy(qvel).float()
        force_data = torch.from_numpy(force).float()
        ee_data = torch.from_numpy(ee_pos).float()
        action_data = torch.from_numpy(action).float() # 🌟 注意：这里是纯粹的变长 action，不带任何 np.zeros 填充！
        force_seq_data = torch.from_numpy(force_seq).float()

        # 换轴与归一化
        image_data = torch.einsum('k h w c -> k c h w', image_data) / 255.0
        action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        qvel_data = (qvel_data - self.norm_stats["qvel_mean"]) / self.norm_stats["qvel_std"]
        force_data = (force_data - self.norm_stats["force_mean"]) / self.norm_stats["force_std"]
        ee_data = (ee_data - self.norm_stats["ee_mean"]) / self.norm_stats["ee_std"]
        force_seq_data = (force_seq_data - self.norm_stats["force_mean"]) / self.norm_stats["force_std"]

        return image_data, qpos_data, qvel_data, force_data, ee_data, action_data, force_seq_data

def pad_collate(batch):
    """
    batch 是一个 list，每个元素是 __getitem__ 返回的 (image_data, qpos_data, qvel_data, force_data, ee_data, action_data, force_seq_data)
    """
    images = [item[0] for item in batch]
    qpos = [item[1] for item in batch]
    qvel = [item[2] for item in batch]
    force = [item[3] for item in batch]
    ee = [item[4] for item in batch]
    actions = [item[5] for item in batch]
    force_seqs = [item[6] for item in batch]

    # Stack 固定长度的张量
    images = torch.stack(images, dim=0)
    qpos = torch.stack(qpos, dim=0)
    qvel = torch.stack(qvel, dim=0)
    force = torch.stack(force, dim=0)
    ee = torch.stack(ee, dim=0)

    # 🌟 动态寻找当前 batch 里最长的那个序列长度，自动用 0.0 补齐
    actions_padded = pad_sequence(actions, batch_first=True, padding_value=0.0)
    force_seqs_padded = pad_sequence(force_seqs, batch_first=True, padding_value=0.0)
    assert force_seqs_padded.shape[:2] == actions_padded.shape[:2], \
        f"force_seqs and actions must have same padded shape: {force_seqs_padded.shape} vs {actions_padded.shape}"

    is_pad = torch.ones(actions_padded.shape[:2], dtype=torch.bool)
    for i, a in enumerate(actions):
        is_pad[i, :len(a)] = False

    return images, qpos, qvel, force, ee, actions_padded, force_seqs_padded, is_pad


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

    # 🌟 串联所有变长数据，优雅计算整体统计量
    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    all_action_data = torch.cat(all_action_data, dim=0)
    all_qvel_data = torch.cat(all_qvel_data, dim=0)
    all_force_data = torch.cat(all_force_data, dim=0)
    all_ee_data = torch.cat(all_ee_data, dim=0)

    action_mean = all_action_data.mean(dim=0, keepdim=True)
    action_std = all_action_data.std(dim=0, keepdim=True)
    action_std = torch.clip(action_std, 1e-2, np.inf)

    qpos_mean = all_qpos_data.mean(dim=0, keepdim=True)
    qpos_std = all_qpos_data.std(dim=0, keepdim=True)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf)

    qvel_mean = all_qvel_data.mean(dim=0, keepdim=True)
    qvel_std = all_qvel_data.std(dim=0, keepdim=True)
    qvel_std = torch.clip(qvel_std, 1e-2, np.inf)

    force_mean = all_force_data.mean(dim=0, keepdim=True)
    force_std = all_force_data.std(dim=0, keepdim=True)
    force_std = torch.clip(force_std, 1e-2, np.inf)

    ee_mean = all_ee_data.mean(dim=0, keepdim=True)
    ee_std = all_ee_data.std(dim=0, keepdim=True)
    ee_std = torch.clip(ee_std, 1e-2, np.inf)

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
        "example_qpos": qpos
    }
    return stats


def load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val):
    print(f'\nData from: {dataset_dir}\n')
    train_ratio = 0.8
    shuffled_indices = np.random.permutation(num_episodes)
    train_indices = shuffled_indices[:int(train_ratio * num_episodes)]
    val_indices = shuffled_indices[int(train_ratio * num_episodes):]

    norm_stats = get_norm_stats(dataset_dir, num_episodes)

    train_dataset = EpisodicDataset(train_indices, dataset_dir, camera_names, norm_stats)
    val_dataset = EpisodicDataset(val_indices, dataset_dir, camera_names, norm_stats)
    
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