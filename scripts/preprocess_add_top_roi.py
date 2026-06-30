#!/usr/bin/env python3
import argparse
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np


STATUS_DETECTED = 0
STATUS_TRACKED = 1
STATUS_LOST = 2
# Camera keys now match physical views after the 2026-06-29 top/angle migration.
TOP_CAMERA_KEY = "/observations/images/top"
WRIST_CAMERA_KEY = "/observations/images/angle"
TOP_YOLO_MODEL = Path(
    "/home/franka3/Projects/Yolo/runs/detect/"
    "top_finetune_1/weights/best.pt"
)
WRIST_YOLO_MODEL = Path(
    "/home/franka3/Projects/Yolo/runs/detect/"
    "wrist_finetune_v3_hard_mining/weights/best.pt"
)


@dataclass(frozen=True)
class TrackerOutput:
    center: np.ndarray
    velocity: np.ndarray
    confidence: float
    status: int
    roi_state: np.ndarray
    tracking_phase: str


@dataclass(frozen=True)
class Detection:
    center: np.ndarray
    confidence: float
    reset_tracking: bool = False


class StableCenterTracker:
    def __init__(
        self,
        alpha,
        short_missing,
        long_missing,
        velocity_decay,
        center_bounds=None,
    ):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if short_missing < 0 or long_missing < short_missing:
            raise ValueError("missing thresholds must satisfy 0 <= short <= long")
        if not 0.0 <= velocity_decay <= 1.0:
            raise ValueError("velocity_decay must be in [0, 1]")
        self.alpha = float(alpha)
        self.short_missing = int(short_missing)
        self.long_missing = int(long_missing)
        self.velocity_decay = float(velocity_decay)
        if center_bounds is not None:
            if len(center_bounds) != 4:
                raise ValueError(
                    "center_bounds must contain four bounds"
                )
            x_min, x_max, y_min, y_max = map(
                float,
                center_bounds,
            )
            if not (
                0.0 <= x_min < x_max <= 1.0
                and 0.0 <= y_min < y_max <= 1.0
            ):
                raise ValueError(
                    "center_bounds must be ordered within [0, 1]"
                )
            self.center_bounds = (
                x_min,
                x_max,
                y_min,
                y_max,
            )
        else:
            self.center_bounds = None
        self.center = None
        self.velocity = np.zeros(2, dtype=np.float32)
        self.missing_count = 0
        self.has_detected = False

    def _clamp(self, center, width, height):
        if self.center_bounds is None:
            x_min, x_max = 0.0, float(width - 1)
            y_min, y_max = 0.0, float(height - 1)
        else:
            x_min = self.center_bounds[0] * width
            x_max = self.center_bounds[1] * width
            y_min = self.center_bounds[2] * height
            y_max = self.center_bounds[3] * height
        return np.array(
            [
                np.clip(center[0], x_min, x_max),
                np.clip(center[1], y_min, y_max),
            ],
            dtype=np.float32,
        )

    def update(
        self,
        detected_center,
        confidence,
        width,
        height,
        reset_tracking=False,
    ):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")

        if detected_center is not None:
            detected = np.asarray(detected_center, dtype=np.float32)
            if detected.shape != (2,):
                raise ValueError("detected_center must have shape (2,)")
            previous = self.center.copy() if self.center is not None else None
            if not self.has_detected or reset_tracking:
                self.center = self._clamp(detected, width, height)
                self.velocity = np.zeros(2, dtype=np.float32)
            else:
                predicted = self.center + self.velocity
                candidate = (
                    self.alpha * detected + (1.0 - self.alpha) * predicted
                )
                self.center = self._clamp(candidate, width, height)
                self.velocity = self.center - previous
            self.has_detected = True
            self.missing_count = 0
            status = STATUS_DETECTED
            current_conf = float(confidence)
            phase = "detected"
        elif not self.has_detected:
            self.center = np.array(
                [width / 2.0, height / 2.0],
                dtype=np.float32,
            )
            self.velocity = np.zeros(2, dtype=np.float32)
            status = STATUS_LOST
            current_conf = 0.0
            phase = "initial_lost"
        else:
            self.missing_count += 1
            if self.missing_count <= self.long_missing:
                previous = self.center.copy()
                self.center = self._clamp(
                    self.center + self.velocity,
                    width,
                    height,
                )
                actual_motion = self.center - previous
                self.velocity = (
                    actual_motion * self.velocity_decay
                )
                status = STATUS_TRACKED
                phase = (
                    "short_prediction"
                    if self.missing_count <= self.short_missing
                    else "decaying_prediction"
                )
            else:
                self.velocity = np.zeros(2, dtype=np.float32)
                status = STATUS_LOST
                phase = "lost"
            current_conf = 0.0

        flags = np.eye(3, dtype=np.float32)[status]
        roi_state = np.array(
            [
                self.center[0] / width,
                self.center[1] / height,
                current_conf,
                self.velocity[0] / width,
                self.velocity[1] / height,
                flags[0],
                flags[1],
                flags[2],
            ],
            dtype=np.float32,
        )
        return TrackerOutput(
            center=self.center.copy(),
            velocity=self.velocity.copy(),
            confidence=current_conf,
            status=status,
            roi_state=roi_state,
            tracking_phase=phase,
        )


class TopTemporalAssociator:
    def __init__(
        self,
        gate_radius=120.0,
        reacquire_frames=3,
        reacquire_radius=50.0,
        workspace=(0.05, 0.95, 0.42, 0.98),
    ):
        if gate_radius <= 0.0:
            raise ValueError("gate_radius must be positive")
        if reacquire_frames < 1:
            raise ValueError("reacquire_frames must be at least 1")
        if reacquire_radius <= 0.0:
            raise ValueError("reacquire_radius must be positive")
        if len(workspace) != 4:
            raise ValueError("workspace must contain four bounds")
        x_min, x_max, y_min, y_max = map(float, workspace)
        if not (
            0.0 <= x_min < x_max <= 1.0
            and 0.0 <= y_min < y_max <= 1.0
        ):
            raise ValueError(
                "workspace bounds must be ordered within [0, 1]"
            )
        self.gate_radius = float(gate_radius)
        self.reacquire_frames = int(reacquire_frames)
        self.reacquire_radius = float(reacquire_radius)
        self.workspace = (x_min, x_max, y_min, y_max)
        self._pending = []

    @property
    def pending_count(self):
        return len(self._pending)

    def _clear_pending(self):
        self._pending.clear()

    def _in_workspace(self, detection, width, height):
        x_min, x_max, y_min, y_max = self.workspace
        normalized_x = float(detection.center[0]) / float(width)
        normalized_y = float(detection.center[1]) / float(height)
        return (
            x_min <= normalized_x <= x_max
            and y_min <= normalized_y <= y_max
        )

    def _update_pending(self, candidates):
        if not candidates:
            self._clear_pending()
            return None

        if not self._pending:
            candidate = max(
                candidates,
                key=lambda item: item.confidence,
            )
            self._pending.append(candidate)
        else:
            latest_center = self._pending[-1].center
            candidate = min(
                candidates,
                key=lambda item: float(
                    np.linalg.norm(item.center - latest_center)
                ),
            )
            distance = float(
                np.linalg.norm(candidate.center - latest_center)
            )
            if distance > self.reacquire_radius:
                self._pending = [candidate]
            else:
                self._pending.append(candidate)

        if len(self._pending) < self.reacquire_frames:
            return None

        confirmed = Detection(
            center=np.mean(
                [item.center for item in self._pending],
                axis=0,
            ).astype(np.float32),
            confidence=float(self._pending[-1].confidence),
            reset_tracking=True,
        )
        self._clear_pending()
        return confirmed

    def select(self, candidates, tracker, width, height):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        workspace_candidates = [
            candidate
            for candidate in candidates
            if self._in_workspace(candidate, width, height)
        ]
        if not workspace_candidates:
            self._clear_pending()
            return None

        if tracker.has_detected:
            predicted_center = tracker.center + tracker.velocity
            near_candidates = []
            for candidate in workspace_candidates:
                distance = float(
                    np.linalg.norm(
                        candidate.center - predicted_center
                    )
                )
                if distance <= self.gate_radius:
                    near_candidates.append(
                        (distance, candidate)
                    )
            if near_candidates:
                self._clear_pending()
                near_candidates.sort(
                    key=lambda item: (
                        item[0],
                        -item[1].confidence,
                    )
                )
                selected = near_candidates[0][1]
                if tracker.missing_count > tracker.long_missing:
                    return Detection(
                        center=selected.center.copy(),
                        confidence=selected.confidence,
                        reset_tracking=True,
                    )
                return selected
            if tracker.missing_count <= tracker.long_missing:
                self._clear_pending()
                return None

        return self._update_pending(workspace_candidates)


def crop_and_resize_roi(
    image,
    center,
    roi_width,
    roi_height,
):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape [H, W, 3]")
    if roi_width <= 0 or roi_height <= 0:
        raise ValueError(
            "ROI width and height must be positive"
        )

    height, width = image.shape[:2]
    cx, cy = np.asarray(center, dtype=np.float32)
    x0 = int(np.floor(cx - roi_width / 2.0))
    y0 = int(np.floor(cy - roi_height / 2.0))
    x1 = x0 + int(roi_width)
    y1 = y0 + int(roi_height)

    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - width)
    pad_bottom = max(0, y1 - height)
    padded = cv2.copyMakeBorder(
        image,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_REPLICATE,
    )
    crop = padded[
        y0 + pad_top:y1 + pad_top,
        x0 + pad_left:x1 + pad_left,
    ]
    if crop.shape[:2] != (roi_height, roi_width):
        raise RuntimeError(f"unexpected crop shape: {crop.shape}")
    resized = cv2.resize(
        crop,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    return resized.astype(np.uint8, copy=False)


def select_detections(
    boxes,
    confidences,
    classes,
    class_id=0,
    confidence_threshold=0.25,
):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
    classes = np.asarray(classes, dtype=np.float32).reshape(-1)
    if not (len(boxes) == len(confidences) == len(classes)):
        raise ValueError(
            "boxes, confidences, and classes must have matching lengths"
        )

    detections = []
    for box, confidence, class_value in zip(
        boxes,
        confidences,
        classes,
    ):
        if int(class_value) != int(class_id):
            continue
        if float(confidence) < float(confidence_threshold):
            continue
        x0, y0, x1, y1 = box
        detections.append(
            Detection(
                center=np.array(
                    [(x0 + x1) / 2.0, (y0 + y1) / 2.0],
                    dtype=np.float32,
                ),
                confidence=float(confidence),
            )
        )
    return detections


def select_best_detection(
    boxes,
    confidences,
    classes,
    class_id=0,
    confidence_threshold=0.25,
):
    detections = select_detections(
        boxes,
        confidences,
        classes,
        class_id=class_id,
        confidence_threshold=confidence_threshold,
    )
    if not detections:
        return None
    return max(detections, key=lambda item: item.confidence)


class YoloSampleDetector:
    def __init__(self, weights_path, confidence_threshold=0.25, class_id=0):
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        self.confidence_threshold = float(confidence_threshold)
        self.class_id = int(class_id)

    def detect_all(self, image):
        results = self.model.predict(
            image,
            classes=[self.class_id],
            conf=self.confidence_threshold,
            verbose=False,
        )
        if (
            not results
            or results[0].boxes is None
            or len(results[0].boxes) == 0
        ):
            return []
        boxes = results[0].boxes
        return select_detections(
            boxes.xyxy.detach().cpu().numpy(),
            boxes.conf.detach().cpu().numpy(),
            boxes.cls.detach().cpu().numpy(),
            class_id=self.class_id,
            confidence_threshold=self.confidence_threshold,
        )

    def detect(self, image):
        detections = self.detect_all(image)
        if not detections:
            return None
        return max(detections, key=lambda item: item.confidence)


def _replace_dataset(group, name, shape, dtype, **kwargs):
    if name in group:
        del group[name]
    return group.create_dataset(
        name,
        shape=shape,
        dtype=dtype,
        **kwargs,
    )


def _validate_camera_dataset(root, key):
    if key not in root:
        raise ValueError(f"missing camera dataset: {key}")
    dataset = root[key]
    if (
        dataset.ndim != 4
        or dataset.shape[-1] != 3
        or dataset.shape[0] == 0
    ):
        raise ValueError(
            f"invalid camera dataset {key}: shape={dataset.shape}"
        )
    return dataset


def _process_camera_stream(
    source,
    roi_dataset,
    state_dataset,
    center_dataset,
    status_dataset,
    conf_dataset,
    detector,
    tracker,
    roi_width,
    roi_height,
    associator=None,
):
    counts = np.zeros(3, dtype=np.int64)
    detected_confidences = []
    height, width = source.shape[1:3]
    for index in range(source.shape[0]):
        image = source[index]
        try:
            if associator is None:
                detection = detector.detect(image)
            else:
                candidates = detector.detect_all(image)
                detection = associator.select(
                    candidates,
                    tracker,
                    width,
                    height,
                )
        except Exception as exc:
            print(f"[WARN] detector failed at frame {index}: {exc}")
            if associator is not None:
                associator.select(
                    [],
                    tracker,
                    width,
                    height,
                )
            detection = None
        output = tracker.update(
            None if detection is None else detection.center,
            0.0 if detection is None else detection.confidence,
            width,
            height,
            reset_tracking=(
                False
                if detection is None
                else detection.reset_tracking
            ),
        )
        roi_dataset[index] = crop_and_resize_roi(
            image,
            output.center,
            roi_width,
            roi_height,
        )
        state_dataset[index] = output.roi_state
        center_dataset[index] = output.center
        status_dataset[index] = output.status
        conf_dataset[index] = output.confidence
        counts[output.status] += 1
        if output.status == STATUS_DETECTED:
            detected_confidences.append(output.confidence)
    total = int(source.shape[0])
    return {
        "detected_ratio": float(counts[STATUS_DETECTED] / total),
        "tracked_ratio": float(counts[STATUS_TRACKED] / total),
        "lost_ratio": float(counts[STATUS_LOST] / total),
        "mean_conf": (
            float(np.mean(detected_confidences))
            if detected_confidences
            else 0.0
        ),
        "roi_shape": tuple(roi_dataset.shape),
    }


def process_episode(
    source_path,
    output_path,
    top_detector,
    wrist_detector,
    roi_width,
    roi_height,
    alpha,
    short_missing,
    long_missing,
    velocity_decay,
    top_associator=None,
    top_only=False,
):
    source_path = Path(source_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        shutil.copy2(source_path, temp_path)
        with h5py.File(temp_path, "r+") as root:
            top = _validate_camera_dataset(root, TOP_CAMERA_KEY)
            image_group = root["/observations/images"]
            roi_group = root.require_group("/observations/roi")
            stream_stats = {}
            streams = [
                (
                    "top",
                    top,
                    top_detector,
                    top_associator,
                )
            ]
            if not top_only:
                wrist = _validate_camera_dataset(
                    root,
                    WRIST_CAMERA_KEY,
                )
                streams.append(
                    ("wrist", wrist, wrist_detector, None)
                )
            for prefix, source, detector, associator in streams:
                length, height, width, channels = source.shape
                roi_image = _replace_dataset(
                    image_group,
                    f"{prefix}_roi",
                    (length, height, width, channels),
                    np.uint8,
                    chunks=(
                        1,
                        min(height, 64),
                        min(width, 64),
                        channels,
                    ),
                    compression="gzip",
                    shuffle=True,
                )
                state = _replace_dataset(
                    roi_group,
                    f"{prefix}_roi_state",
                    (length, 8),
                    np.float32,
                )
                center = _replace_dataset(
                    roi_group,
                    f"{prefix}_roi_center",
                    (length, 2),
                    np.float32,
                )
                status = _replace_dataset(
                    roi_group,
                    f"{prefix}_roi_status",
                    (length,),
                    np.uint8,
                )
                confidence = _replace_dataset(
                    roi_group,
                    f"{prefix}_roi_conf",
                    (length,),
                    np.float32,
                )
                tracker = StableCenterTracker(
                    alpha,
                    short_missing,
                    long_missing,
                    velocity_decay,
                    center_bounds=(
                        None
                        if associator is None
                        else associator.workspace
                    ),
                )
                stream_stats[prefix] = _process_camera_stream(
                    source,
                    roi_image,
                    state,
                    center,
                    status,
                    confidence,
                    detector,
                    tracker,
                    roi_width,
                    roi_height,
                    associator=associator,
                )
            root.flush()
            for prefix, source, _, _ in streams:
                if (
                    root[f"/observations/images/{prefix}_roi"].shape[0]
                    != source.shape[0]
                ):
                    raise RuntimeError(
                        f"{prefix} ROI length validation failed"
                    )
                if root[
                    f"/observations/roi/{prefix}_roi_state"
                ].shape != (source.shape[0], 8):
                    raise RuntimeError(
                        f"{prefix} state validation failed"
                    )
        os.replace(temp_path, output_path)
        return stream_stats
    finally:
        if temp_path.exists():
            temp_path.unlink()


def validate_run_paths(input_dir, output_dir, inplace):
    input_path = Path(input_dir).expanduser().resolve()
    if not input_path.is_dir():
        raise ValueError(
            f"input_dir is not a directory: {input_path}"
        )
    if inplace:
        if (
            output_dir is not None
            and Path(output_dir).expanduser().resolve() != input_path
        ):
            raise ValueError(
                "--inplace cannot target a different output_dir"
            )
        return input_path
    if output_dir is None:
        raise ValueError(
            "--output_dir is required without --inplace"
        )
    output_path = Path(output_dir).expanduser().resolve()
    if output_path == input_path:
        raise ValueError(
            "output_dir must differ from input_dir without --inplace"
        )
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def _print_episode_stats(name, stats):
    print(name)
    for stream in ("top", "wrist"):
        if stream not in stats:
            continue
        item = stats[stream]
        print(
            f"  {stream}: "
            f"detected={item['detected_ratio']:.4f} "
            f"tracked={item['tracked_ratio']:.4f} "
            f"lost={item['lost_ratio']:.4f} "
            f"mean_conf={item['mean_conf']:.4f} "
            f"roi_shape={item['roi_shape']}"
        )


def _validate_numeric_args(args):
    if args.roi_width <= 0 or args.roi_height <= 0:
        raise ValueError(
            "--roi_width and --roi_height must be positive"
        )
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be in [0, 1]")
    if (
        args.short_missing < 0
        or args.long_missing < args.short_missing
    ):
        raise ValueError(
            "missing thresholds must satisfy 0 <= short <= long"
        )
    if not 0.0 <= args.velocity_decay <= 1.0:
        raise ValueError(
            "--velocity_decay must be in [0, 1]"
        )
    if args.top_gate_radius <= 0.0:
        raise ValueError("--top_gate_radius must be positive")
    if args.top_reacquire_frames < 1:
        raise ValueError(
            "--top_reacquire_frames must be at least 1"
        )
    if args.top_reacquire_radius <= 0.0:
        raise ValueError(
            "--top_reacquire_radius must be positive"
        )
    if not (
        0.0
        <= args.top_workspace_x_min
        < args.top_workspace_x_max
        <= 1.0
    ):
        raise ValueError(
            "top workspace x bounds must be ordered within [0, 1]"
        )
    if not (
        0.0
        <= args.top_workspace_y_min
        < args.top_workspace_y_max
        <= 1.0
    ):
        raise ValueError(
            "top workspace y bounds must be ordered within [0, 1]"
        )


def _episode_sort_key(path):
    try:
        return 0, int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 1, path.name


def run_batch(args):
    _validate_numeric_args(args)
    output_dir = validate_run_paths(
        args.input_dir,
        args.output_dir,
        args.inplace,
    )
    input_dir = Path(args.input_dir).expanduser().resolve()
    episodes = sorted(
        input_dir.glob("episode_*.hdf5"),
        key=_episode_sort_key,
    )
    if not episodes:
        raise ValueError(
            f"no episode_*.hdf5 files found in {input_dir}"
        )

    print(f"Loading top YOLO: {TOP_YOLO_MODEL}")
    top_detector = YoloSampleDetector(TOP_YOLO_MODEL)
    wrist_detector = None
    if not args.top_only:
        print(f"Loading wrist YOLO: {WRIST_YOLO_MODEL}")
        wrist_detector = YoloSampleDetector(WRIST_YOLO_MODEL)

    failures = []
    success_count = 0
    for source in episodes:
        destination = (
            source if args.inplace else output_dir / source.name
        )
        try:
            top_associator = TopTemporalAssociator(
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
            stats = process_episode(
                source,
                destination,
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
            _print_episode_stats(source.name, stats)
            success_count += 1
        except Exception as exc:
            failures.append((source.name, str(exc)))
            print(f"[ERROR] {source.name}: {exc}")

    print(
        f"Done: total={len(episodes)} "
        f"success={success_count} failed={len(failures)}"
    )
    for name, error in failures:
        print(f"  failed {name}: {error}")
    return 1 if failures else 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Add stable top/wrist ROI streams "
            "to ACT HDF5 episodes."
        )
    )
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir")
    parser.add_argument("--roi_width", type=int, default=320)
    parser.add_argument("--roi_height", type=int, default=240)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--short_missing", type=int, default=5)
    parser.add_argument("--long_missing", type=int, default=15)
    parser.add_argument(
        "--velocity_decay",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--top_gate_radius",
        type=float,
        default=120.0,
    )
    parser.add_argument(
        "--top_reacquire_frames",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--top_reacquire_radius",
        type=float,
        default=50.0,
    )
    parser.add_argument(
        "--top_workspace_x_min",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--top_workspace_x_max",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--top_workspace_y_min",
        type=float,
        default=0.42,
    )
    parser.add_argument(
        "--top_workspace_y_max",
        type=float,
        default=0.98,
    )
    parser.add_argument("--top_only", action="store_true")
    parser.add_argument("--inplace", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    return run_batch(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
