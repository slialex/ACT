# ROI-ACT Data Preprocessing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate `scripts/preprocess_add_top_roi.py`, which safely augments every ACT episode with stable top/wrist ROI images and 8D ROI tracking states.

**Architecture:** Keep all preprocessing behavior in one importable script with four isolated units: causal center tracker, fixed-size edge-padded cropper, YOLO detector adapter, and atomic HDF5 episode processor. Unit and integration tests inject fake detections, while only the final smoke test loads the real YOLO models.

**Tech Stack:** Python 3, NumPy, OpenCV, h5py, Ultralytics YOLO, standard-library `unittest`.

**Execution environment:** `/home/franka3/miniconda3/envs/yolov8/bin/python`

---

## File Structure

- Create: `/home/franka3/Projects/ACT/scripts/__init__.py`
  - Makes preprocessing helpers importable by tests.
- Create: `/home/franka3/Projects/ACT/scripts/preprocess_add_top_roi.py`
  - Tracker, cropper, YOLO adapter, HDF5 writer, CLI, and reporting.
- Create: `/home/franka3/Projects/ACT/tests/test_roi_preprocessing.py`
  - Tracker, crop, HDF5 safety, and CLI argument tests.
- Modify: `/home/franka3/Projects/ACT/SESSION.md`
  - Record implementation and smoke-test results.

---

### Task 1: Stable Causal Tracker

**Files:**
- Create: `scripts/__init__.py`
- Create: `scripts/preprocess_add_top_roi.py`
- Create: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Write failing tracker tests**

Create `tests/test_roi_preprocessing.py`:

```python
import unittest

import numpy as np

from scripts.preprocess_add_top_roi import (
    STATUS_DETECTED,
    STATUS_LOST,
    STATUS_TRACKED,
    StableCenterTracker,
)


class StableCenterTrackerTest(unittest.TestCase):
    def test_initial_missing_frame_uses_image_center_and_lost_state(self):
        tracker = StableCenterTracker(
            alpha=0.7,
            short_missing=5,
            long_missing=15,
            velocity_decay=0.8,
        )

        output = tracker.update(None, confidence=0.0, width=640, height=480)

        np.testing.assert_allclose(output.center, [320.0, 240.0])
        np.testing.assert_allclose(output.velocity, [0.0, 0.0])
        self.assertEqual(output.status, STATUS_LOST)
        np.testing.assert_allclose(
            output.roi_state,
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        )

    def test_detection_uses_prediction_aware_ema(self):
        tracker = StableCenterTracker(0.7, 5, 15, 0.8)
        first = tracker.update([100.0, 120.0], 0.9, 640, 480)
        second = tracker.update([110.0, 120.0], 0.8, 640, 480)
        third = tracker.update([130.0, 120.0], 0.7, 640, 480)

        np.testing.assert_allclose(first.center, [100.0, 120.0])
        np.testing.assert_allclose(second.center, [107.0, 120.0])
        np.testing.assert_allclose(second.velocity, [7.0, 0.0])
        np.testing.assert_allclose(third.center, [125.2, 120.0], atol=1e-5)
        self.assertEqual(third.status, STATUS_DETECTED)

    def test_missing_frames_predict_then_freeze_as_lost(self):
        tracker = StableCenterTracker(0.7, 1, 2, 0.5)
        tracker.update([100.0, 100.0], 0.9, 640, 480)
        tracker.update([110.0, 100.0], 0.9, 640, 480)

        missing_1 = tracker.update(None, 0.0, 640, 480)
        missing_2 = tracker.update(None, 0.0, 640, 480)
        lost = tracker.update(None, 0.0, 640, 480)
        lost_again = tracker.update(None, 0.0, 640, 480)

        self.assertEqual(missing_1.status, STATUS_TRACKED)
        self.assertEqual(missing_2.status, STATUS_TRACKED)
        self.assertEqual(lost.status, STATUS_LOST)
        np.testing.assert_allclose(lost.velocity, [0.0, 0.0])
        np.testing.assert_allclose(lost_again.center, lost.center)

    def test_reacquisition_is_smoothed_and_center_is_clamped(self):
        tracker = StableCenterTracker(0.7, 1, 1, 0.5)
        tracker.update([630.0, 470.0], 0.9, 640, 480)
        tracker.update(None, 0.0, 640, 480)
        reacquired = tracker.update([700.0, 600.0], 0.8, 640, 480)

        self.assertEqual(reacquired.status, STATUS_DETECTED)
        self.assertGreaterEqual(reacquired.center[0], 0.0)
        self.assertLessEqual(reacquired.center[0], 639.0)
        self.assertGreaterEqual(reacquired.center[1], 0.0)
        self.assertLessEqual(reacquired.center[1], 479.0)
        self.assertEqual(int(reacquired.roi_state[5:].sum()), 1)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
cd /home/franka3/Projects/ACT
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.StableCenterTrackerTest -v
```

Expected: FAIL because `scripts.preprocess_add_top_roi` does not exist.

- [ ] **Step 3: Implement tracker and output record**

Create `scripts/__init__.py` as an empty file.

Add to `scripts/preprocess_add_top_roi.py`:

```python
#!/usr/bin/env python3
from dataclasses import dataclass

import numpy as np


STATUS_DETECTED = 0
STATUS_TRACKED = 1
STATUS_LOST = 2


@dataclass(frozen=True)
class TrackerOutput:
    center: np.ndarray
    velocity: np.ndarray
    confidence: float
    status: int
    roi_state: np.ndarray
    tracking_phase: str


class StableCenterTracker:
    def __init__(self, alpha, short_missing, long_missing, velocity_decay):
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
        self.center = None
        self.velocity = np.zeros(2, dtype=np.float32)
        self.missing_count = 0
        self.has_detected = False

    @staticmethod
    def _clamp(center, width, height):
        return np.array([
            np.clip(center[0], 0.0, float(width - 1)),
            np.clip(center[1], 0.0, float(height - 1)),
        ], dtype=np.float32)

    def update(self, detected_center, confidence, width, height):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")

        if detected_center is not None:
            detected = np.asarray(detected_center, dtype=np.float32)
            if detected.shape != (2,):
                raise ValueError("detected_center must have shape (2,)")
            previous = self.center.copy() if self.center is not None else None
            if not self.has_detected:
                self.center = detected
                self.velocity = np.zeros(2, dtype=np.float32)
            else:
                predicted = self.center + self.velocity
                self.center = self.alpha * detected + (1.0 - self.alpha) * predicted
                self.velocity = self.center - previous
            self.center = self._clamp(self.center, width, height)
            self.has_detected = True
            self.missing_count = 0
            status = STATUS_DETECTED
            current_conf = float(confidence)
            phase = "detected"
        elif not self.has_detected:
            self.center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
            self.velocity = np.zeros(2, dtype=np.float32)
            status = STATUS_LOST
            current_conf = 0.0
            phase = "initial_lost"
        else:
            self.missing_count += 1
            if self.missing_count <= self.long_missing:
                self.center = self._clamp(self.center + self.velocity, width, height)
                self.velocity = self.velocity * self.velocity_decay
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
        roi_state = np.array([
            self.center[0] / width,
            self.center[1] / height,
            current_conf,
            self.velocity[0] / width,
            self.velocity[1] / height,
            flags[0],
            flags[1],
            flags[2],
        ], dtype=np.float32)
        return TrackerOutput(
            center=self.center.copy(),
            velocity=self.velocity.copy(),
            confidence=current_conf,
            status=status,
            roi_state=roi_state,
            tracking_phase=phase,
        )
```

- [ ] **Step 4: Run tracker tests and verify GREEN**

Run the command from Step 2.

Expected: all tracker tests PASS.

- [ ] **Step 5: Commit tracker**

```bash
git add scripts/__init__.py scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: add stable ROI center tracker"
```

---

### Task 2: Fixed ROI Crop With Edge Padding

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Write failing crop tests**

Append:

```python
from scripts.preprocess_add_top_roi import crop_and_resize_roi


class ROICropTest(unittest.TestCase):
    def test_center_crop_resizes_to_source_shape(self):
        image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)

        roi = crop_and_resize_roi(image, center=[4.0, 3.0], roi_size=4)

        self.assertEqual(roi.shape, image.shape)
        self.assertEqual(roi.dtype, np.uint8)

    def test_corner_crop_uses_replicated_edge_padding(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[0, 0] = [10, 20, 30]

        roi = crop_and_resize_roi(image, center=[0.0, 0.0], roi_size=4)

        np.testing.assert_array_equal(roi[0, 0], [10, 20, 30])

    def test_crop_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            crop_and_resize_roi(np.zeros((4, 4), dtype=np.uint8), [2, 2], 4)
        with self.assertRaises(ValueError):
            crop_and_resize_roi(np.zeros((4, 4, 3), dtype=np.uint8), [2, 2], 0)
```

- [ ] **Step 2: Run crop tests and verify RED**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.ROICropTest -v
```

Expected: FAIL because `crop_and_resize_roi` is missing.

- [ ] **Step 3: Implement crop helper**

Add:

```python
import cv2


def crop_and_resize_roi(image, center, roi_size):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape [H, W, 3]")
    if roi_size <= 0:
        raise ValueError("roi_size must be positive")

    height, width = image.shape[:2]
    cx, cy = np.asarray(center, dtype=np.float32)
    x0 = int(np.floor(cx - roi_size / 2.0))
    y0 = int(np.floor(cy - roi_size / 2.0))
    x1 = x0 + int(roi_size)
    y1 = y0 + int(roi_size)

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
    if crop.shape[:2] != (roi_size, roi_size):
        raise RuntimeError(f"unexpected crop shape: {crop.shape}")
    resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.uint8, copy=False)
```

- [ ] **Step 4: Run tracker and crop tests**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing -v
```

Expected: PASS.

- [ ] **Step 5: Commit cropper**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: add edge-padded ROI cropping"
```

---

### Task 3: Detector Adapter And Frame Processing

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Write failing detector-selection test**

Append:

```python
from scripts.preprocess_add_top_roi import Detection, select_best_detection


class DetectionSelectionTest(unittest.TestCase):
    def test_selects_highest_confidence_class_zero_box(self):
        boxes = np.array([
            [10, 20, 30, 40],
            [100, 120, 140, 180],
            [200, 220, 260, 280],
        ], dtype=np.float32)
        confidences = np.array([0.8, 0.95, 0.7], dtype=np.float32)
        classes = np.array([0, 1, 0], dtype=np.float32)

        detection = select_best_detection(
            boxes,
            confidences,
            classes,
            class_id=0,
            confidence_threshold=0.25,
        )

        np.testing.assert_allclose(detection.center, [20.0, 30.0])
        self.assertAlmostEqual(detection.confidence, 0.8, places=6)

    def test_returns_none_when_no_valid_sample_detection_exists(self):
        detection = select_best_detection(
            np.array([[0, 0, 10, 10]], dtype=np.float32),
            np.array([0.2], dtype=np.float32),
            np.array([0], dtype=np.float32),
            class_id=0,
            confidence_threshold=0.25,
        )

        self.assertIsNone(detection)
```

- [ ] **Step 2: Run test and verify RED**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.DetectionSelectionTest -v
```

Expected: FAIL because selection helpers are missing.

- [ ] **Step 3: Implement detector-neutral selection and YOLO adapter**

Add:

```python
@dataclass(frozen=True)
class Detection:
    center: np.ndarray
    confidence: float


def select_best_detection(boxes, confidences, classes, class_id=0, confidence_threshold=0.25):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
    classes = np.asarray(classes, dtype=np.float32).reshape(-1)
    if not (len(boxes) == len(confidences) == len(classes)):
        raise ValueError("boxes, confidences, and classes must have matching lengths")

    valid = np.where(
        (classes.astype(np.int64) == int(class_id))
        & (confidences >= float(confidence_threshold))
    )[0]
    if len(valid) == 0:
        return None
    index = valid[np.argmax(confidences[valid])]
    x0, y0, x1, y1 = boxes[index]
    return Detection(
        center=np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float32),
        confidence=float(confidences[index]),
    )


class YoloSampleDetector:
    def __init__(self, weights_path, confidence_threshold=0.25, class_id=0):
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        self.confidence_threshold = float(confidence_threshold)
        self.class_id = int(class_id)

    def detect(self, image):
        results = self.model.predict(
            image,
            classes=[self.class_id],
            conf=self.confidence_threshold,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None
        boxes = results[0].boxes
        return select_best_detection(
            boxes.xyxy.detach().cpu().numpy(),
            boxes.conf.detach().cpu().numpy(),
            boxes.cls.detach().cpu().numpy(),
            class_id=self.class_id,
            confidence_threshold=self.confidence_threshold,
        )
```

- [ ] **Step 4: Run all unit tests**

Run:

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing -v
```

Expected: PASS without loading a real YOLO model.

- [ ] **Step 5: Commit detector adapter**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: add ROI sample detector adapter"
```

---

### Task 4: Atomic HDF5 Episode Augmentation

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Write failing HDF5 integration tests**

Append:

```python
import tempfile
from pathlib import Path

import h5py

from scripts.preprocess_add_top_roi import process_episode


class SequenceDetector:
    def __init__(self, detections):
        self.detections = iter(detections)

    def detect(self, image):
        return next(self.detections)


class HDF5EpisodeProcessingTest(unittest.TestCase):
    def _write_episode(self, path, frames=4):
        top = np.zeros((frames, 6, 8, 3), dtype=np.uint8)
        wrist = np.zeros((frames, 6, 8, 3), dtype=np.uint8)
        for index in range(frames):
            top[index] = index * 10
            wrist[index] = index * 20
        with h5py.File(path, "w") as root:
            root.attrs["sim"] = False
            obs = root.create_group("observations")
            images = obs.create_group("images")
            images.create_dataset("top", data=top)
            images.create_dataset("angle", data=wrist)
            obs.create_dataset("qpos", data=np.ones((frames, 7), dtype=np.float32))
            root.create_dataset("action", data=np.ones((frames, 7), dtype=np.float32))

    def test_non_inplace_processing_preserves_source_and_adds_both_roi_streams(self):
        detections = [
            Detection(np.array([4.0, 3.0], dtype=np.float32), 0.9),
            None,
            None,
            Detection(np.array([5.0, 3.0], dtype=np.float32), 0.8),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.hdf5"
            output = Path(tmpdir) / "output.hdf5"
            self._write_episode(source)
            source_bytes = source.read_bytes()

            stats = process_episode(
                source,
                output,
                top_detector=SequenceDetector(detections.copy()),
                wrist_detector=SequenceDetector(detections.copy()),
                roi_size=4,
                alpha=0.7,
                short_missing=1,
                long_missing=2,
                velocity_decay=0.8,
            )

            self.assertEqual(source.read_bytes(), source_bytes)
            with h5py.File(output, "r") as root:
                self.assertEqual(root["/observations/images/top_roi"].shape, (4, 6, 8, 3))
                self.assertEqual(root["/observations/images/wrist_roi"].shape, (4, 6, 8, 3))
                self.assertEqual(root["/observations/roi/top_roi_state"].shape, (4, 8))
                self.assertEqual(root["/observations/roi/wrist_roi_state"].shape, (4, 8))
                self.assertEqual(root["/observations/qpos"].shape, (4, 7))
                self.assertFalse(bool(root.attrs["sim"]))
            self.assertAlmostEqual(sum(stats["top"][key] for key in (
                "detected_ratio", "tracked_ratio", "lost_ratio"
            )), 1.0)

    def test_invalid_episode_does_not_replace_existing_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.hdf5"
            output = Path(tmpdir) / "output.hdf5"
            with h5py.File(source, "w") as root:
                root.create_group("observations")
            output.write_bytes(b"keep-me")

            with self.assertRaises(ValueError):
                process_episode(
                    source,
                    output,
                    SequenceDetector([]),
                    SequenceDetector([]),
                    roi_size=4,
                    alpha=0.7,
                    short_missing=1,
                    long_missing=2,
                    velocity_decay=0.8,
                )

            self.assertEqual(output.read_bytes(), b"keep-me")
```

- [ ] **Step 2: Run integration tests and verify RED**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.HDF5EpisodeProcessingTest -v
```

Expected: FAIL because `process_episode` is missing.

- [ ] **Step 3: Implement dataset creation and stream processing**

Add constants and helpers:

```python
import os
import shutil
import tempfile
from pathlib import Path

import h5py


# This dataset's historical labels are physically swapped.
TOP_CAMERA_KEY = "/observations/images/angle"
WRIST_CAMERA_KEY = "/observations/images/top"


def _replace_dataset(group, name, shape, dtype, **kwargs):
    if name in group:
        del group[name]
    return group.create_dataset(name, shape=shape, dtype=dtype, **kwargs)


def _validate_camera_dataset(root, key):
    if key not in root:
        raise ValueError(f"missing camera dataset: {key}")
    dataset = root[key]
    if dataset.ndim != 4 or dataset.shape[-1] != 3 or dataset.shape[0] == 0:
        raise ValueError(f"invalid camera dataset {key}: shape={dataset.shape}")
    return dataset


def _process_camera_stream(source, roi_dataset, state_dataset, center_dataset,
                           status_dataset, conf_dataset, detector, tracker, roi_size):
    counts = np.zeros(3, dtype=np.int64)
    detected_confidences = []
    height, width = source.shape[1:3]
    for index in range(source.shape[0]):
        image = source[index]
        try:
            detection = detector.detect(image)
        except Exception as exc:
            print(f"[WARN] detector failed at frame {index}: {exc}")
            detection = None
        output = tracker.update(
            None if detection is None else detection.center,
            0.0 if detection is None else detection.confidence,
            width,
            height,
        )
        roi_dataset[index] = crop_and_resize_roi(image, output.center, roi_size)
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
        "mean_conf": float(np.mean(detected_confidences)) if detected_confidences else 0.0,
        "roi_shape": tuple(roi_dataset.shape),
    }
```

- [ ] **Step 4: Implement atomic `process_episode`**

Add:

```python
def process_episode(source_path, output_path, top_detector, wrist_detector,
                    roi_size, alpha, short_missing, long_missing, velocity_decay):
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
            wrist = _validate_camera_dataset(root, WRIST_CAMERA_KEY)
            if top.shape[0] != wrist.shape[0]:
                raise ValueError(
                    f"camera length mismatch: top={top.shape[0]} wrist={wrist.shape[0]}"
                )
            image_group = root["/observations/images"]
            roi_group = root.require_group("/observations/roi")
            stream_stats = {}
            for prefix, source, detector in (
                ("top", top, top_detector),
                ("wrist", wrist, wrist_detector),
            ):
                length, height, width, channels = source.shape
                roi_image = _replace_dataset(
                    image_group,
                    f"{prefix}_roi",
                    (length, height, width, channels),
                    np.uint8,
                    chunks=(1, height, width, channels),
                    compression="gzip",
                    shuffle=True,
                )
                state = _replace_dataset(roi_group, f"{prefix}_roi_state", (length, 8), np.float32)
                center = _replace_dataset(roi_group, f"{prefix}_roi_center", (length, 2), np.float32)
                status = _replace_dataset(roi_group, f"{prefix}_roi_status", (length,), np.uint8)
                confidence = _replace_dataset(roi_group, f"{prefix}_roi_conf", (length,), np.float32)
                tracker = StableCenterTracker(
                    alpha, short_missing, long_missing, velocity_decay
                )
                stream_stats[prefix] = _process_camera_stream(
                    source, roi_image, state, center, status, confidence,
                    detector, tracker, roi_size,
                )
            root.flush()
            for prefix, source in (("top", top), ("wrist", wrist)):
                if root[f"/observations/images/{prefix}_roi"].shape[0] != source.shape[0]:
                    raise RuntimeError(f"{prefix} ROI length validation failed")
                if root[f"/observations/roi/{prefix}_roi_state"].shape != (source.shape[0], 8):
                    raise RuntimeError(f"{prefix} state validation failed")
        os.replace(temp_path, output_path)
        return stream_stats
    finally:
        if temp_path.exists():
            temp_path.unlink()
```

- [ ] **Step 5: Run all tests and verify GREEN**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing -v
```

Expected: all tests PASS.

- [ ] **Step 6: Commit HDF5 processor**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: add atomic ROI HDF5 augmentation"
```

---

### Task 5: Batch CLI And Reporting

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Write failing argument validation tests**

Append:

```python
from scripts.preprocess_add_top_roi import validate_run_paths


class RunPathValidationTest(unittest.TestCase):
    def test_non_inplace_rejects_same_input_and_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            with self.assertRaises(ValueError):
                validate_run_paths(path, path, inplace=False)

    def test_inplace_uses_input_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            self.assertEqual(validate_run_paths(path, None, inplace=True), path.resolve())
```

- [ ] **Step 2: Run test and verify RED**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.RunPathValidationTest -v
```

Expected: FAIL because `validate_run_paths` is missing.

- [ ] **Step 3: Implement fixed model paths, CLI, and reporting**

Add:

```python
import argparse


TOP_YOLO_MODEL = Path(
    "/home/franka3/Projects/Yolo/runs/detect/top_finetune_1/weights/best.pt"
)
WRIST_YOLO_MODEL = Path(
    "/home/franka3/Projects/Yolo/runs/detect/"
    "wrist_finetune_v3_hard_mining/weights/best.pt"
)


def validate_run_paths(input_dir, output_dir, inplace):
    input_path = Path(input_dir).expanduser().resolve()
    if not input_path.is_dir():
        raise ValueError(f"input_dir is not a directory: {input_path}")
    if inplace:
        if output_dir is not None and Path(output_dir).expanduser().resolve() != input_path:
            raise ValueError("--inplace cannot target a different output_dir")
        return input_path
    if output_dir is None:
        raise ValueError("--output_dir is required without --inplace")
    output_path = Path(output_dir).expanduser().resolve()
    if output_path == input_path:
        raise ValueError("output_dir must differ from input_dir without --inplace")
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def _print_episode_stats(name, stats):
    print(name)
    for stream in ("top", "wrist"):
        item = stats[stream]
        print(
            f"  {stream}: detected={item['detected_ratio']:.4f} "
            f"tracked={item['tracked_ratio']:.4f} "
            f"lost={item['lost_ratio']:.4f} "
            f"mean_conf={item['mean_conf']:.4f} "
            f"roi_shape={item['roi_shape']}"
        )


def run_batch(args):
    output_dir = validate_run_paths(args.input_dir, args.output_dir, args.inplace)
    input_dir = Path(args.input_dir).expanduser().resolve()
    episodes = sorted(input_dir.glob("episode_*.hdf5"))
    if not episodes:
        raise ValueError(f"no episode_*.hdf5 files found in {input_dir}")
    top_detector = YoloSampleDetector(TOP_YOLO_MODEL)
    wrist_detector = YoloSampleDetector(WRIST_YOLO_MODEL)
    failures = []
    success_count = 0
    for source in episodes:
        destination = source if args.inplace else output_dir / source.name
        try:
            stats = process_episode(
                source,
                destination,
                top_detector,
                wrist_detector,
                args.roi_size,
                args.alpha,
                args.short_missing,
                args.long_missing,
                args.velocity_decay,
            )
            _print_episode_stats(source.name, stats)
            success_count += 1
        except Exception as exc:
            failures.append((source.name, str(exc)))
            print(f"[ERROR] {source.name}: {exc}")
    print(
        f"Done: total={len(episodes)} success={success_count} failed={len(failures)}"
    )
    for name, error in failures:
        print(f"  failed {name}: {error}")
    return 1 if failures else 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Add stable top/wrist ROI streams to ACT HDF5 episodes."
    )
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir")
    parser.add_argument("--roi_size", type=int, default=320)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--short_missing", type=int, default=5)
    parser.add_argument("--long_missing", type=int, default=15)
    parser.add_argument("--velocity_decay", type=float, default=0.8)
    parser.add_argument("--inplace", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    return run_batch(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run full test suite**

```bash
cd /home/franka3/Projects/ACT
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest discover -s tests -v
```

Expected: all ROI preprocessing tests and existing ACT tests PASS.

- [ ] **Step 5: Verify CLI help and model files**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python \
  scripts/preprocess_add_top_roi.py --help
test -f /home/franka3/Projects/Yolo/runs/detect/top_finetune_1/weights/best.pt
test -f /home/franka3/Projects/Yolo/runs/detect/wrist_finetune_v3_hard_mining/weights/best.pt
```

Expected: help lists all required arguments and both model checks exit 0.

- [ ] **Step 6: Commit CLI**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: add ROI preprocessing batch CLI"
```

---

### Task 6: Real Episode Smoke Test And Visual Inspection Artifact

**Files:**
- Modify: `SESSION.md`
- Generated outside git: `/tmp/roi_act_smoke/`

- [ ] **Step 1: Prepare an isolated one-episode input**

```bash
rm -rf /tmp/roi_act_smoke
mkdir -p /tmp/roi_act_smoke/input /tmp/roi_act_smoke/output
ln -s \
  /home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21/episode_0.hdf5 \
  /tmp/roi_act_smoke/input/episode_0.hdf5
```

Expected: the real source is referenced read-only through the smoke-test input.

- [ ] **Step 2: Run both YOLO models on episode 0**

```bash
cd /home/franka3/Projects/ACT
/home/franka3/miniconda3/envs/yolov8/bin/python \
  scripts/preprocess_add_top_roi.py \
  --input_dir /tmp/roi_act_smoke/input \
  --output_dir /tmp/roi_act_smoke/output \
  --roi_size 320 \
  --alpha 0.7 \
  --short_missing 5 \
  --long_missing 15 \
  --velocity_decay 0.8
```

Expected:

- command exits 0;
- per-camera ratios and shapes are printed;
- output file contains 753 frames for both ROI streams;
- source file checksum remains unchanged.

- [ ] **Step 3: Validate the output file structurally**

Run:

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python - <<'PY'
import h5py
import numpy as np

path = "/tmp/roi_act_smoke/output/episode_0.hdf5"
with h5py.File(path, "r") as root:
    for stream in ("top", "wrist"):
        image = root[f"/observations/images/{stream}_roi"]
        state = root[f"/observations/roi/{stream}_roi_state"]
        status = root[f"/observations/roi/{stream}_roi_status"][:]
        assert image.shape == (753, 480, 640, 3), image.shape
        assert state.shape == (753, 8), state.shape
        assert np.allclose(state[:, 5:].sum(axis=1), 1.0)
        assert set(np.unique(status)).issubset({0, 1, 2})
        ratios = [(status == value).mean() for value in (0, 1, 2)]
        assert np.isclose(sum(ratios), 1.0)
        print(stream, image.shape, state.shape, ratios)
PY
```

Expected: assertions pass.

- [ ] **Step 4: Generate a contact sheet**

Run:

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python - <<'PY'
import cv2
import h5py
import numpy as np

source_path = "/tmp/roi_act_smoke/input/episode_0.hdf5"
output_path = "/tmp/roi_act_smoke/output/episode_0.hdf5"
indices = [0, 100, 200, 300, 500, 752]
rows = []
with h5py.File(source_path, "r") as source, h5py.File(output_path, "r") as output:
    for index in indices:
        top = source["/observations/images/angle"][index]
        top_roi = output["/observations/images/top_roi"][index]
        wrist = source["/observations/images/top"][index]
        wrist_roi = output["/observations/images/wrist_roi"][index]
        rows.append(np.concatenate([top, top_roi, wrist, wrist_roi], axis=1))
sheet = np.concatenate(rows, axis=0)
cv2.imwrite("/tmp/roi_act_smoke/contact_sheet.jpg", sheet)
print("/tmp/roi_act_smoke/contact_sheet.jpg", sheet.shape)
PY
```

Expected: contact sheet exists and shows columns `top | top_roi | wrist | wrist_roi`.

- [ ] **Step 5: Inspect the contact sheet**

Use the image viewer on:

`/tmp/roi_act_smoke/contact_sheet.jpg`

Verify:

- ROI follows the sample rather than the brush or dish edge;
- missing detections do not cause center jumps;
- edge padding has no black bands;
- top and wrist views are not swapped.

- [ ] **Step 6: Update SESSION**

Record:

- tests executed and pass count;
- top/wrist detected/tracked/lost ratios;
- output shapes;
- contact-sheet path;
- whether full 198-episode processing is ready.

- [ ] **Step 7: Commit smoke-test documentation**

```bash
git add SESSION.md
git commit -m "docs: record ROI preprocessing smoke test"
```

---

## Full Dataset Command

Run only after episode 0 passes structural and visual inspection:

```bash
cd /home/franka3/Projects/ACT
/home/franka3/miniconda3/envs/yolov8/bin/python \
  scripts/preprocess_add_top_roi.py \
  --input_dir /home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21 \
  --output_dir /home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21_roi \
  --roi_size 320 \
  --alpha 0.7 \
  --short_missing 5 \
  --long_missing 15 \
  --velocity_decay 0.8
```

Do not use `--inplace` for the first full-dataset run.

## Completion Criteria

- Tracker, cropper, detector selection, HDF5 safety, and CLI tests pass.
- The real YOLO models load in the `yolov8` environment.
- Episode 0 produces both ROI streams and all eight state/metadata datasets.
- Episode 0 source file remains unchanged.
- Structural validation and contact-sheet inspection pass.
- Only after those checks is the full dataset command approved.

## Execution Result

- Implemented `scripts/preprocess_add_top_roi.py` and
  `tests/test_roi_preprocessing.py`.
- Added 15 passing tests covering tracking, clamping, crop padding, detector
  selection, physical camera mapping, HDF5 safety, and CLI path validation.
- Real `episode_0` smoke test passed:
  - top: detected `0.5618`, tracked `0.1965`, lost `0.2417`,
    mean confidence `0.7356`;
  - wrist: detected `0.3108`, tracked `0.2975`, lost `0.3918`,
    mean confidence `0.5237`;
  - both ROI shapes: `(753, 480, 640, 3)`.
- Contact sheet:
  `/tmp/roi_act_smoke.Z3MBFu/contact_sheet_mapped.jpg`.
- The first smoke run exposed reversed historical HDF5 camera labels. The
  implementation now maps physical top to `angle` and physical wrist to `top`.
- Full processing is intentionally pending: projected output is about 333 GiB
  while current free space is about 433 GiB.

---

### Task 7: Migrate Square ROI To 320x240 Rectangular ROI

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`
- Modify: `SESSION.md`

- [ ] **Step 1: Write failing rectangular crop and CLI tests**

Update crop calls to use separate width and height and add:

```python
def test_rectangular_crop_uses_requested_width_and_height_before_resize(self):
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[2:4, 2:6] = 255

    roi = crop_and_resize_roi(
        image,
        center=[4.0, 3.0],
        roi_width=4,
        roi_height=2,
    )

    self.assertEqual(roi.shape, image.shape)


def test_cli_uses_separate_roi_width_and_height(self):
    args = parse_args(["--input_dir", "/tmp/input"])
    self.assertEqual(args.roi_width, 320)
    self.assertEqual(args.roi_height, 240)
    self.assertFalse(hasattr(args, "roi_size"))
```

- [ ] **Step 2: Run tests and verify RED**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python \
  -m unittest discover -s tests -p 'test_roi_preprocessing.py' -v
```

Expected: FAIL because crop and CLI still use `roi_size`.

- [ ] **Step 3: Implement rectangular crop API**

Change the crop helper to:

```python
def crop_and_resize_roi(image, center, roi_width, roi_height):
    if roi_width <= 0 or roi_height <= 0:
        raise ValueError("ROI width and height must be positive")
    x0 = int(np.floor(cx - roi_width / 2.0))
    y0 = int(np.floor(cy - roi_height / 2.0))
    x1 = x0 + int(roi_width)
    y1 = y0 + int(roi_height)
    ...
    if crop.shape[:2] != (roi_height, roi_width):
        raise RuntimeError(f"unexpected crop shape: {crop.shape}")
```

Thread `roi_width` and `roi_height` through `_process_camera_stream`,
`process_episode`, `run_batch`, and every test call.

- [ ] **Step 4: Replace CLI argument**

Remove:

```python
parser.add_argument("--roi_size", type=int, default=320)
```

Add:

```python
parser.add_argument("--roi_width", type=int, default=320)
parser.add_argument("--roi_height", type=int, default=240)
```

Validate both values as positive.

- [ ] **Step 5: Run tests and CLI verification**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python \
  -m unittest discover -s tests -p 'test_roi_preprocessing.py' -v
/home/franka3/miniconda3/envs/yolov8/bin/python \
  scripts/preprocess_add_top_roi.py --help
```

Expected: all tests PASS and help lists `--roi_width` and `--roi_height` only.

- [ ] **Step 6: Re-run episode 0 smoke test**

```bash
env CUDA_VISIBLE_DEVICES=0 \
  /home/franka3/miniconda3/envs/yolov8/bin/python \
  scripts/preprocess_add_top_roi.py \
  --input_dir /tmp/roi_act_smoke.Z3MBFu/input \
  --output_dir /tmp/roi_act_smoke.Z3MBFu/output \
  --roi_width 320 \
  --roi_height 240 \
  --alpha 0.7 \
  --short_missing 5 \
  --long_missing 15 \
  --velocity_decay 0.8
```

Expected: both streams succeed with output shape `(753, 480, 640, 3)`.

**Execution result:**

- Replaced `--roi_size` with `--roi_width` and `--roi_height`.
- Crop helper now validates and extracts exact
  `[roi_height, roi_width, 3]` regions.
- 18 tests pass.
- Episode 0 smoke statistics are unchanged:
  - top: `0.5618/0.1965/0.2417`, mean confidence `0.7356`;
  - wrist: `0.3108/0.2975/0.3918`, mean confidence `0.5237`.
- Rectangular contact sheet:
  `/tmp/roi_act_smoke.Z3MBFu/contact_sheet_320x240.jpg`.
