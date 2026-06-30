#!/usr/bin/env python3
import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import h5py


MIGRATION_ATTR = "top_angle_swapped_to_physical_names"
MIGRATION_TIME_ATTR = "top_angle_swap_utc"
MIGRATION_NOTE_ATTR = "top_angle_swap_note"
TEMP_TOP_KEY = "__tmp_top_angle_swap_top"


@dataclass
class SwapResult:
    path: Path
    swapped: bool
    reason: str


def dataset_metadata(dataset):
    return {
        "shape": list(dataset.shape),
        "dtype": str(dataset.dtype),
        "chunks": list(dataset.chunks) if dataset.chunks is not None else None,
        "compression": dataset.compression,
        "compression_opts": dataset.compression_opts,
    }


def inspect_camera_metadata(path):
    with h5py.File(path, "r") as root:
        images = root["observations/images"]
        return {
            "path": str(path),
            "top": dataset_metadata(images["top"]),
            "angle": dataset_metadata(images["angle"]),
            "top_roi": dataset_metadata(images["top_roi"]) if "top_roi" in images else None,
            "wrist_roi": dataset_metadata(images["wrist_roi"]) if "wrist_roi" in images else None,
            "already_swapped": bool(images.attrs.get(MIGRATION_ATTR, False)),
        }


def swap_top_angle_camera_keys(path):
    path = Path(path)
    with h5py.File(path, "r+") as root:
        images = root["observations/images"]
        if bool(images.attrs.get(MIGRATION_ATTR, False)):
            return SwapResult(path, False, "already_swapped")
        missing = [name for name in ("top", "angle") if name not in images]
        if missing:
            return SwapResult(path, False, f"missing_keys:{','.join(missing)}")
        if TEMP_TOP_KEY in images:
            return SwapResult(path, False, f"temporary_key_exists:{TEMP_TOP_KEY}")

        images.move("top", TEMP_TOP_KEY)
        images.move("angle", "top")
        images.move(TEMP_TOP_KEY, "angle")
        images.attrs[MIGRATION_ATTR] = True
        images.attrs[MIGRATION_TIME_ATTR] = datetime.now(timezone.utc).isoformat()
        images.attrs[MIGRATION_NOTE_ATTR] = (
            "Renamed camera keys so /observations/images/top is physical top "
            "and /observations/images/angle is physical wrist. ROI streams were not swapped."
        )
        root.flush()
    return SwapResult(path, True, "swapped")


def iter_episode_paths(dataset_dir):
    return sorted(Path(dataset_dir).glob("episode_*.hdf5"))


def migrate_dataset(dataset_dir, manifest_path):
    paths = iter_episode_paths(dataset_dir)
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    swapped = 0
    skipped = 0
    with manifest_path.open("w") as manifest:
        for path in paths:
            metadata = inspect_camera_metadata(path)
            result = swap_top_angle_camera_keys(path)
            metadata["result"] = {
                "swapped": result.swapped,
                "reason": result.reason,
            }
            manifest.write(json.dumps(metadata, sort_keys=True) + "\n")
            if result.swapped:
                swapped += 1
            else:
                skipped += 1
            print(f"{path.name}: {result.reason}", flush=True)
    print(
        f"Done: total={len(paths)} swapped={swapped} skipped={skipped} manifest={manifest_path}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Swap ACT HDF5 top/angle image keys so names match physical cameras."
    )
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--manifest_path", required=True)
    args = parser.parse_args()
    migrate_dataset(args.dataset_dir, args.manifest_path)


if __name__ == "__main__":
    main()
