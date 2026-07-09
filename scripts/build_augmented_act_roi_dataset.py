#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np


REQUIRED_BASE_KEYS = (
    "/action",
    "/observations/qpos",
    "/observations/qvel",
    "/observations/force",
    "/observations/ee_pos",
    "/observations/images/top",
    "/observations/images/angle",
)
REQUIRED_ROI_KEYS = (
    "/observations/images/top_roi",
    "/observations/images/wrist_roi",
    "/observations/roi/top_roi_state",
    "/observations/roi/top_roi_center",
    "/observations/roi/top_roi_status",
    "/observations/roi/top_roi_conf",
    "/observations/roi/wrist_roi_state",
    "/observations/roi/wrist_roi_center",
    "/observations/roi/wrist_roi_status",
    "/observations/roi/wrist_roi_conf",
)


def nearest_indices(t_remote, t_ref):
    t_remote = np.asarray(t_remote, dtype=np.float64)
    t_ref = np.asarray(t_ref, dtype=np.float64)
    if t_remote.ndim != 1 or t_ref.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    if len(t_remote) == 0:
        raise ValueError("reference timestamps cannot align to an empty time stream")

    idx = np.searchsorted(t_remote, t_ref)
    idx0 = np.clip(idx - 1, 0, len(t_remote) - 1)
    idx1 = np.clip(idx, 0, len(t_remote) - 1)
    return np.where(
        np.abs(t_remote[idx0] - t_ref) <= np.abs(t_remote[idx1] - t_ref),
        idx0,
        idx1,
    )


def _episode_sort_key(path):
    try:
        return 0, int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 1, path.name


def _episode_id(path):
    try:
        return int(Path(path).stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid episode filename: {path}") from exc


def list_episode_paths(dataset_dir):
    return sorted(Path(dataset_dir).glob("episode_*.hdf5"), key=_episode_sort_key)


def _require_dataset(root, key):
    if key not in root:
        raise ValueError(f"missing required dataset: {key}")
    return root[key]


def validate_training_episode(path, require_roi=True):
    path = Path(path)
    with h5py.File(path, "r") as root:
        keys = list(REQUIRED_BASE_KEYS)
        if require_roi:
            keys.extend(REQUIRED_ROI_KEYS)
        datasets = {key: _require_dataset(root, key) for key in keys}

        lengths = {}
        for key, dataset in datasets.items():
            if dataset.ndim == 0:
                raise ValueError(f"{path.name}:{key} must have a frame dimension")
            lengths[key] = int(dataset.shape[0])
        if min(lengths.values()) <= 0:
            raise ValueError(f"{path.name} has an empty required stream: {lengths}")

        if datasets["/action"].shape[1:] != (7,):
            raise ValueError(f"{path.name}: /action must have shape [T, 7]")
        for key in ("/observations/qpos", "/observations/qvel"):
            if datasets[key].shape[1:] != (7,):
                raise ValueError(f"{path.name}: {key} must have shape [T, 7]")
        for key in ("/observations/force", "/observations/ee_pos"):
            if datasets[key].shape[1:] != (3,):
                raise ValueError(f"{path.name}: {key} must have shape [T, 3]")
        for key in (
            "/observations/images/top",
            "/observations/images/angle",
            "/observations/images/top_roi",
            "/observations/images/wrist_roi",
        ):
            if key in datasets and datasets[key].ndim != 4:
                raise ValueError(f"{path.name}: {key} must have shape [T, H, W, C]")
        core_lengths = {
            key: lengths[key]
            for key in (
                "/action",
                "/observations/qpos",
                "/observations/qvel",
                "/observations/force",
                "/observations/ee_pos",
            )
        }
        if len(set(core_lengths.values())) != 1:
            raise ValueError(f"{path.name} has mismatched core lengths: {core_lengths}")
        if require_roi:
            paired_lengths = {
                "top": [
                    lengths["/observations/images/top"],
                    lengths["/observations/images/top_roi"],
                    lengths["/observations/roi/top_roi_state"],
                    lengths["/observations/roi/top_roi_center"],
                    lengths["/observations/roi/top_roi_status"],
                    lengths["/observations/roi/top_roi_conf"],
                ],
                "wrist": [
                    lengths["/observations/images/angle"],
                    lengths["/observations/images/wrist_roi"],
                    lengths["/observations/roi/wrist_roi_state"],
                    lengths["/observations/roi/wrist_roi_center"],
                    lengths["/observations/roi/wrist_roi_status"],
                    lengths["/observations/roi/wrist_roi_conf"],
                ],
            }
            for stream_name, stream_lengths in paired_lengths.items():
                if len(set(stream_lengths)) != 1:
                    raise ValueError(
                        f"{path.name} has mismatched {stream_name} ROI lengths: {stream_lengths}"
                    )


def convert_raw_episode_to_act(raw_path, output_path):
    raw_path = Path(raw_path)
    output_path = Path(output_path)
    if not raw_path.is_file():
        raise FileNotFoundError(f"raw episode not found: {raw_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with h5py.File(raw_path, "r") as fin, h5py.File(temp_path, "w") as fout:
            t_robot = fin["time_remote"][()]
            qpos_raw = fin["observations/qpos"][()]
            qvel_raw = fin["observations/qvel"][()]
            force_raw = fin["ee_state/force"][()]
            filtered_force_raw = fin["ee_state/filtered_force"][()]
            ee_pos_raw = fin["ee_state/pos"][()]

            cam0_frames = fin["observations/images/cam0"]
            cam1_frames = fin["observations/images/cam1"]
            t_cam0 = fin["cam0_timestamps/time_host"][()]
            t_cam1 = fin["cam1_timestamps/time_host"][()]

            cam0_len = min(cam0_frames.shape[0], len(t_cam0))
            cam1_len = min(cam1_frames.shape[0], len(t_cam1))
            if cam0_len < 2:
                raise ValueError(f"{raw_path.name}: need at least two cam0 frames")
            if cam1_len < 1:
                raise ValueError(f"{raw_path.name}: need at least one cam1 frame")

            t_ref_full = np.asarray(t_cam0[:cam0_len], dtype=np.float64)
            robot_idx_full = nearest_indices(t_robot, t_ref_full)
            qpos_full = qpos_raw[robot_idx_full].astype(np.float32)
            qvel_full = qvel_raw[robot_idx_full].astype(np.float32)
            force_full = force_raw[robot_idx_full].astype(np.float32)
            filtered_force_full = filtered_force_raw[robot_idx_full].astype(np.float32)
            ee_pos_full = ee_pos_raw[robot_idx_full].astype(np.float32)

            t_ref = t_ref_full[:-1]
            robot_idx = robot_idx_full[:-1]
            cam1_idx = nearest_indices(t_cam1[:cam1_len], t_ref)
            frames = len(t_ref)

            fout.create_dataset("time", data=t_ref.astype(np.float64))
            fout.create_dataset("action", data=qpos_full[1:].astype(np.float32))
            obs = fout.create_group("observations")
            obs.create_dataset("qpos", data=qpos_full[:-1])
            obs.create_dataset("qvel", data=qvel_full[:-1])
            obs.create_dataset("force", data=force_full[:-1])
            obs.create_dataset("ee_pos", data=ee_pos_full[:-1])

            images = obs.create_group("images")
            images.create_dataset(
                "angle",
                data=cam0_frames[:frames].astype(np.uint8),
                shuffle=True,
            )
            images.create_dataset(
                "top",
                data=cam1_frames[:cam1_len][cam1_idx].astype(np.uint8),
                shuffle=True,
            )

            additional = fout.create_group("additional")
            additional.create_dataset("robot_idx_for_cam0", data=robot_idx)
            additional.create_dataset("cam1_idx_for_cam0", data=cam1_idx)
            additional.create_dataset("filtered_force", data=filtered_force_full[:-1])

            fout.attrs["sim"] = False
            fout.attrs["total_frames"] = frames
            fout.attrs["source_raw_file"] = str(raw_path)
            fout.attrs["source_raw_episode_id"] = _episode_id(raw_path)
            fout.attrs["time_reference"] = "cam0_host_time"
            fout.attrs["camera_mapping"] = "cam0->angle,cam1->top"
            fout.attrs["converted_at"] = datetime.now().isoformat(timespec="seconds")

        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return {
        "raw_episode": raw_path.name,
        "output_episode": output_path.name,
        "frames": int(frames),
    }


def build_split(num_episodes, seed=0, train_ratio=0.8):
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")
    indices = np.random.RandomState(seed).permutation(num_episodes)
    train_count = int(train_ratio * num_episodes)
    return {
        "num_episodes": int(num_episodes),
        "split_seed": int(seed),
        "train_episode_ids": [int(item) for item in indices[:train_count]],
        "val_episode_ids": [int(item) for item in indices[train_count:]],
    }


def write_split(path, split):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temp_path.write_text(
        json.dumps(split, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def _link_or_copy_file(source, destination, mode):
    if destination.exists():
        return "existing"
    if mode == "copy":
        shutil.copy2(source, destination)
        return "copied"
    try:
        os.link(source, destination)
        return "hardlinked"
    except OSError:
        shutil.copy2(source, destination)
        return "copied"


def prepare_output_dataset(base_dataset, output_dataset, base_mode, resume):
    base_dataset = Path(base_dataset).expanduser().resolve()
    output_dataset = Path(output_dataset).expanduser().resolve()
    if base_dataset == output_dataset:
        raise ValueError("output dataset must differ from base dataset")
    if output_dataset.exists() and not resume:
        existing = list(output_dataset.glob("episode_*.hdf5"))
        if existing:
            raise FileExistsError(
                f"{output_dataset} already contains episodes; use --resume or choose another output"
            )
    output_dataset.mkdir(parents=True, exist_ok=True)

    base_paths = list_episode_paths(base_dataset)
    if not base_paths:
        raise ValueError(f"no base episodes found in {base_dataset}")
    expected_ids = list(range(len(base_paths)))
    actual_ids = [_episode_id(path) for path in base_paths]
    if actual_ids != expected_ids:
        raise ValueError(
            f"base episodes must be continuous from 0; got first IDs {actual_ids[:5]}"
        )

    counts = {"existing": 0, "hardlinked": 0, "copied": 0}
    for source in base_paths:
        destination = output_dataset / source.name
        action = _link_or_copy_file(source, destination, base_mode)
        counts[action] += 1
        validate_training_episode(destination, require_roi=True)
    return len(base_paths), counts


def _make_roi_detectors(top_only):
    try:
        import preprocess_add_top_roi as roi
    except ImportError:
        from scripts import preprocess_add_top_roi as roi

    print(f"Loading top YOLO: {roi.TOP_YOLO_MODEL}")
    top_detector = roi.YoloSampleDetector(roi.TOP_YOLO_MODEL)
    wrist_detector = None
    if not top_only:
        print(f"Loading wrist YOLO: {roi.WRIST_YOLO_MODEL}")
        wrist_detector = roi.YoloSampleDetector(roi.WRIST_YOLO_MODEL)
    return roi, top_detector, wrist_detector


def convert_new_raw_episodes(args, start_episode_id):
    raw_paths = list_episode_paths(args.raw_dir)
    if args.limit is not None:
        raw_paths = raw_paths[: args.limit]
    if not raw_paths:
        raise ValueError(f"no raw episodes found in {args.raw_dir}")

    staging_dir = Path(args.staging_dir).expanduser().resolve() if args.staging_dir else (
        Path(args.output_dataset).expanduser().resolve() / ".conversion_staging"
    )
    staging_dir.mkdir(parents=True, exist_ok=True)

    roi = top_detector = wrist_detector = None
    if not args.skip_roi:
        roi, top_detector, wrist_detector = _make_roi_detectors(args.top_only)

    manifest = []
    for ordinal, raw_path in enumerate(raw_paths):
        output_id = start_episode_id + ordinal
        final_path = Path(args.output_dataset).expanduser().resolve() / f"episode_{output_id}.hdf5"
        if final_path.exists() and args.resume:
            validate_training_episode(final_path, require_roi=not args.skip_roi)
            print(f"[SKIP] {final_path.name} already exists")
            continue
        if final_path.exists():
            raise FileExistsError(f"destination already exists: {final_path}")

        basic_path = staging_dir / f"episode_{output_id}.hdf5"
        summary = convert_raw_episode_to_act(raw_path, basic_path)
        if args.skip_roi:
            os.replace(basic_path, final_path)
            stats = {}
        else:
            top_associator = roi.TopTemporalAssociator(
                gate_radius=args.top_gate_radius,
                reacquire_frames=args.top_reacquire_frames,
                reacquire_radius=args.top_reacquire_radius,
                workspace=(
                    args.top_workspace_x_min,
                    args.top_workspace_x_max,
                    args.top_workspace_y_min,
                    args.top_workspace_y_max,
                ),
            )
            stats = roi.process_episode(
                basic_path,
                final_path,
                top_detector,
                wrist_detector,
                args.roi_width,
                args.roi_height,
                args.alpha,
                args.short_missing,
                args.long_missing,
                args.velocity_decay,
                top_associator=top_associator,
                top_only=args.top_only,
            )
            if basic_path.exists() and not args.keep_staging:
                basic_path.unlink()
        validate_training_episode(final_path, require_roi=not args.skip_roi)
        item = {
            **summary,
            "output_episode_id": output_id,
            "source_raw_path": str(raw_path),
            "output_path": str(final_path),
            "roi_stats": stats,
        }
        manifest.append(item)
        print(f"[OK] {raw_path.name} -> {final_path.name} frames={summary['frames']}")
    return manifest


def write_manifest(path, items):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, sort_keys=True) + "\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a 198+new ACT ROI dataset from raw robot episodes."
    )
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--base-dataset", required=True)
    parser.add_argument("--output-dataset", required=True)
    parser.add_argument("--split-path")
    parser.add_argument("--manifest-path")
    parser.add_argument("--staging-dir")
    parser.add_argument("--base-mode", choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-roi", action="store_true")
    parser.add_argument("--top-only", action="store_true")
    parser.add_argument("--keep-staging", action="store_true")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--roi_width", type=int, default=320)
    parser.add_argument("--roi_height", type=int, default=240)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--short_missing", type=int, default=5)
    parser.add_argument("--long_missing", type=int, default=15)
    parser.add_argument("--velocity_decay", type=float, default=0.8)
    parser.add_argument("--top_gate_radius", type=float, default=120.0)
    parser.add_argument("--top_reacquire_frames", type=int, default=3)
    parser.add_argument("--top_reacquire_radius", type=float, default=50.0)
    parser.add_argument("--top_workspace_x_min", type=float, default=0.05)
    parser.add_argument("--top_workspace_x_max", type=float, default=0.95)
    parser.add_argument("--top_workspace_y_min", type=float, default=0.42)
    parser.add_argument("--top_workspace_y_max", type=float, default=0.98)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    raw_paths = list_episode_paths(args.raw_dir)
    if args.limit is not None:
        raw_paths = raw_paths[: args.limit]
    base_paths = list_episode_paths(args.base_dataset)
    total_episodes = len(base_paths) + len(raw_paths)

    split_path = Path(args.split_path).expanduser().resolve() if args.split_path else (
        Path(__file__).resolve().parents[1]
        / "checkpoints"
        / f"{Path(args.output_dataset).name}_split_seed{args.split_seed}.json"
    )
    manifest_path = Path(args.manifest_path).expanduser().resolve() if args.manifest_path else (
        Path(args.output_dataset).expanduser().resolve()
        / f"append_manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    )

    print(f"Base dataset: {Path(args.base_dataset).expanduser().resolve()}")
    print(f"Raw dataset: {Path(args.raw_dir).expanduser().resolve()}")
    print(f"Output dataset: {Path(args.output_dataset).expanduser().resolve()}")
    print(f"Base episodes: {len(base_paths)}")
    print(f"Raw episodes selected: {len(raw_paths)}")
    print(f"Total episodes: {total_episodes}")
    print(f"Split path: {split_path}")
    print(f"Manifest path: {manifest_path}")
    if args.dry_run:
        return 0

    base_count, copy_counts = prepare_output_dataset(
        args.base_dataset,
        args.output_dataset,
        args.base_mode,
        args.resume,
    )
    print(f"Base materialization: {copy_counts}")
    manifest = convert_new_raw_episodes(args, base_count)
    write_manifest(manifest_path, manifest)
    split = build_split(total_episodes, seed=args.split_seed, train_ratio=args.train_ratio)
    write_split(split_path, split)
    print(f"Wrote manifest: {manifest_path}")
    print(f"Wrote split: {split_path}")
    print("Done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
