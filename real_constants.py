# ====== 新增：真实数据的配置 ======
REAL_TASK_CONFIGS = {
    # 你起一个真实任务的名字，比如 real_pick_place
    'real_demo': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_and_place_2026_05_21',  # 你的 hdf5 所在目录
        'num_episodes': 198,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 2000,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },

        'place_brain': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/place_human_brain_slice_2025_12_19',  # 你的 hdf5 所在目录
        'num_episodes': 79,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 150,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'place_brain_with_force': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/place_human_brain_slice_unchanged_actions_with_force_2025_12_19',  # 你的 hdf5 所在目录
        'num_episodes': 79,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 170,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'place_brain_with_force_new_actions': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/place_human_brain_slice_changed_actions_with_force_2025_12_19',  # 你的 hdf5 所在目录
        'num_episodes': 79,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 170,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'pick_brain_with_force_l2_loss': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_brain_slice_2025_1_12',  # 你的 hdf5 所在目录
        'num_episodes': 101,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 290,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'pick_brain_with_force_l1_loss': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_brain_slice_l1_loss_2025_1_12',  # 你的 hdf5 所在目录
        'num_episodes': 101,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 290,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'pick_brain_with_force_l1_loss_bbox': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_brain_slice_l1_loss_bbox_2025_1_12',  # 你的 hdf5 所在目录
        'num_episodes': 101,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 290,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'pick_brain_with_force_l1_loss_roi': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_brain_slice_l1_loss_ROI_2025_1_12',  # 你的 hdf5 所在目录
        'num_episodes': 101,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 290,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle', 'roi_dish'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'place_brain_with_force_new_actions_roi': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/place_human_brain_slice_changed_actions_with_force_ROI_2025_12_19',  # 你的 hdf5 所在目录
        'num_episodes': 79,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 170,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle', 'roi_dish'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'pick_brain_with_force_new_actions_roi_mask': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_brain_slice_l1_loss_ROI_2025_1_12',  # 你的 hdf5 所在目录
        'num_episodes': 101,              # 你现在录了多少个 episode_*.hdf5
        'episode_len': 290,              # 大概一个上限，先随便写一个就行，训练用不上 eval
        'camera_names': ['top', 'angle', 'roi_dish', 'top_mask'] # 和 hdf5 里 /observations/images 下的 key 对齐
    },
        'pick_brain_force_aware': {
        'dataset_dir': '/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21',
        'num_episodes': 198,
        'episode_len': 2000,
        'camera_names': ['top', 'angle']
    },

}
