#!/usr/bin/env python3
"""
Preprocess raw HDF5 episodes for ACT training.

Reads raw episodes from raw_dir, time-aligns high-frequency signals (~100Hz)
with camera frames (~30Hz), converts action from diff to next_qpos format,
and writes processed episodes to output_dir.

Raw data is never modified.
"""

import argparse
import os
import sys
import numpy as np
import h5py
from tqdm import tqdm


def nearest_neighbor_indices(cam_timestamps, high_freq_timestamps):
    """
    For each camera timestamp, find the index of the nearest neighbor
    in high_freq_timestamps using binary search.

    Both arrays are assumed to be monotonically increasing.
    """
    n = len(high_freq_timestamps)
    # searchsorted returns insertion point to maintain sorted order
    indices = np.searchsorted(high_freq_timestamps, cam_timestamps, side='left')
    # Clip to range [1, n-1] so we always have both left and right neighbors
    indices = np.clip(indices, 1, n - 1)

    left = high_freq_timestamps[indices - 1]
    right = high_freq_timestamps[indices]

    left_dists = np.abs(cam_timestamps - left)
    right_dists = np.abs(right - cam_timestamps)

    # Pick the closer neighbor
    mask = right_dists < left_dists
    return np.where(mask, indices, indices - 1)


def process_episode(ep_path, out_path):
    """Process a single raw episode file and write the processed version."""
    with h5py.File(ep_path, 'r') as f:
        # High-frequency signals (~100Hz, N frames)
        qpos = f['observations/qpos'][:]               # (N, 7)
        qvel = f['observations/qvel'][:]               # (N, 7)
        time_local = f['time_local'][:]                 # (N,)
        filtered_force = f['ee_state/filtered_force'][:]  # (N, 3)
        ee_pos = f['ee_state/pos'][:]                   # (N, 3)

        # Camera timestamps (~30Hz, M frames) - both cameras share the same
        cam_ts = f['cam0_timestamps/time_device'][:]    # (M,)

        # Camera images (M, H, W, 3)
        cam0 = f['observations/images/cam0'][:]        # map to "top"
        cam1 = f['observations/images/cam1'][:]        # map to "angle"

    N = len(qpos)
    M = len(cam_ts)
    assert len(qvel) == len(filtered_force) == len(ee_pos) == len(time_local) == N, \
        f"Mismatched signal lengths in episode: qpos={N}, qvel={len(qvel)}, " \
        f"force={len(filtered_force)}, ee={len(ee_pos)}, time={len(time_local)}"

    # ---- Time alignment ----
    # For each camera frame timestamp, find the nearest high-freq index
    indices = nearest_neighbor_indices(cam_ts, time_local)

    # ---- Signal extraction ----
    qpos_aligned = qpos[indices]                     # (M, 7)
    qvel_aligned = qvel[indices]                     # (M, 7)
    force_aligned = filtered_force[indices]          # (M, 3)
    ee_pos_aligned = ee_pos[indices]                 # (M, 3)

    # ---- Action conversion: diff -> next_qpos ----
    # Raw action[t, :7] = qpos[t+1] - qpos[t], last dim always 0.
    # Convert to absolute next_qpos: new_action[t] = qpos[idx+1] (7-dim).
    valid = indices < N - 1
    action_next_qpos = np.zeros((M, 7), dtype=np.float32)
    action_next_qpos[valid] = qpos[indices[valid] + 1]
    # Edge case: if a camera maps to the very last high-freq index,
    # there is no qpos[N]; fall back to current qpos.
    if not np.all(valid):
        n_invalid = np.sum(~valid)
        action_next_qpos[~valid] = qpos[indices[~valid]]

    # ---- Write output ----
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with h5py.File(out_path, 'w') as out:
        out.attrs['sim'] = False

        out.create_dataset('action', data=action_next_qpos, compression='gzip')

        obs_group = out.create_group('observations')
        obs_group.create_dataset('qpos', data=qpos_aligned, compression='gzip')
        obs_group.create_dataset('qvel', data=qvel_aligned, compression='gzip')
        obs_group.create_dataset('force', data=force_aligned, compression='gzip')
        obs_group.create_dataset('ee_pos', data=ee_pos_aligned, compression='gzip')

        images_group = obs_group.create_group('images')
        images_group.create_dataset('top', data=cam0)
        images_group.create_dataset('angle', data=cam1)


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess raw HDF5 episodes for ACT training.'
    )
    parser.add_argument(
        '--raw_dir',
        type=str,
        default='/home/franka3/Projects/data/raw_data/pick_human_brain_slice_2026_05_21',
        help='Directory containing raw episode HDF5 files',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21',
        help='Directory to write processed episode HDF5 files',
    )
    parser.add_argument(
        '--num_episodes',
        type=int,
        default=198,
        help='Number of episodes to process (0 to num_episodes-1)',
    )

    args = parser.parse_args()

    raw_dir = args.raw_dir
    output_dir = args.output_dir
    num_episodes = args.num_episodes

    if not os.path.isdir(raw_dir):
        print(f'Error: raw_dir does not exist: {raw_dir}', file=sys.stderr)
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    print(f'Raw directory:  {raw_dir}')
    print(f'Output directory: {output_dir}')
    print(f'Episodes to process: {num_episodes}')

    for ep_idx in tqdm(range(num_episodes), desc='Processing episodes'):
        ep_path = os.path.join(raw_dir, f'episode_{ep_idx}.hdf5')
        if not os.path.isfile(ep_path):
            tqdm.write(f'Warning: {ep_path} not found, skipping')
            continue

        out_path = os.path.join(output_dir, f'episode_{ep_idx}.hdf5')
        try:
            process_episode(ep_path, out_path)
        except Exception as e:
            tqdm.write(f'Error processing episode {ep_idx}: {e}')
            # Remove partial output if it was created
            if os.path.isfile(out_path):
                os.remove(out_path)
            continue

    print(f'Done. Processed episodes written to: {output_dir}')


if __name__ == '__main__':
    main()
