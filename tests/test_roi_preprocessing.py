import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from scripts.preprocess_add_top_roi import (
    Detection,
    STATUS_DETECTED,
    STATUS_LOST,
    STATUS_TRACKED,
    StableCenterTracker,
    TopTemporalAssociator,
    TOP_CAMERA_KEY,
    WRIST_CAMERA_KEY,
    _episode_sort_key,
    _process_camera_stream,
    _validate_numeric_args,
    crop_and_resize_roi,
    parse_args,
    process_episode,
    select_best_detection,
    select_detections,
    validate_run_paths,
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

    def test_clamped_center_velocity_matches_actual_motion(self):
        tracker = StableCenterTracker(1.0, 1, 2, 0.5)
        tracker.update([638.0, 100.0], 0.9, 640, 480)

        clamped = tracker.update([700.0, 100.0], 0.9, 640, 480)
        next_missing = tracker.update(None, 0.0, 640, 480)

        np.testing.assert_allclose(clamped.center, [639.0, 100.0])
        np.testing.assert_allclose(clamped.velocity, [1.0, 0.0])
        np.testing.assert_allclose(next_missing.center, [639.0, 100.0])
        np.testing.assert_allclose(next_missing.velocity, [0.0, 0.0])

    def test_optional_center_bounds_clamp_missing_prediction(self):
        tracker = StableCenterTracker(
            1.0,
            1,
            2,
            0.8,
            center_bounds=(0.05, 0.95, 0.42, 0.98),
        )
        tracker.update([210.0, 220.0], 0.9, 640, 480)
        tracker.update([210.0, 205.0], 0.9, 640, 480)

        missing = tracker.update(None, 0.0, 640, 480)

        np.testing.assert_allclose(
            missing.center,
            [210.0, 201.6],
            atol=1e-5,
        )
        self.assertEqual(missing.status, STATUS_TRACKED)


class ROICropTest(unittest.TestCase):
    def test_center_crop_resizes_to_source_shape(self):
        image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)

        roi = crop_and_resize_roi(
            image,
            center=[4.0, 3.0],
            roi_width=4,
            roi_height=2,
        )

        self.assertEqual(roi.shape, image.shape)
        self.assertEqual(roi.dtype, np.uint8)

    def test_corner_crop_uses_replicated_edge_padding(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[0, 0] = [10, 20, 30]

        roi = crop_and_resize_roi(
            image,
            center=[0.0, 0.0],
            roi_width=4,
            roi_height=2,
        )

        np.testing.assert_array_equal(roi[0, 0], [10, 20, 30])

    def test_crop_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            crop_and_resize_roi(
                np.zeros((4, 4), dtype=np.uint8),
                [2, 2],
                4,
                2,
            )
        with self.assertRaises(ValueError):
            crop_and_resize_roi(
                np.zeros((4, 4, 3), dtype=np.uint8),
                [2, 2],
                0,
                2,
            )
        with self.assertRaises(ValueError):
            crop_and_resize_roi(
                np.zeros((4, 4, 3), dtype=np.uint8),
                [2, 2],
                4,
                0,
            )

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
        self.assertGreater(float(roi.mean()), 200.0)


class DetectionSelectionTest(unittest.TestCase):
    def test_returns_every_valid_class_zero_detection(self):
        detections = select_detections(
            boxes=np.array(
                [
                    [10, 20, 30, 40],
                    [100, 120, 140, 180],
                    [200, 220, 260, 280],
                ],
                dtype=np.float32,
            ),
            confidences=np.array(
                [0.8, 0.95, 0.7],
                dtype=np.float32,
            ),
            classes=np.array([0, 1, 0], dtype=np.float32),
            class_id=0,
            confidence_threshold=0.25,
        )

        self.assertEqual(len(detections), 2)
        np.testing.assert_allclose(
            detections[0].center,
            [20.0, 30.0],
        )
        np.testing.assert_allclose(
            detections[1].center,
            [230.0, 250.0],
        )

    def test_candidate_extraction_filters_low_confidence(self):
        detections = select_detections(
            boxes=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidences=np.array([0.2], dtype=np.float32),
            classes=np.array([0], dtype=np.float32),
            class_id=0,
            confidence_threshold=0.25,
        )

        self.assertEqual(detections, [])

    def test_selects_highest_confidence_class_zero_box(self):
        boxes = np.array(
            [
                [10, 20, 30, 40],
                [100, 120, 140, 180],
                [200, 220, 260, 280],
            ],
            dtype=np.float32,
        )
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


def make_detection(x, y, confidence=0.8):
    return Detection(
        np.array([x, y], dtype=np.float32),
        confidence,
    )


def make_tracker_with_detection(
    x=260.0,
    y=360.0,
    long_missing=2,
):
    tracker = StableCenterTracker(0.7, 1, long_missing, 0.8)
    tracker.update([x, y], 0.9, 640, 480)
    return tracker


class TopTemporalAssociatorTest(unittest.TestCase):
    def test_rejects_candidate_outside_workspace(self):
        associator = TopTemporalAssociator()
        tracker = StableCenterTracker(0.7, 1, 2, 0.8)

        accepted = associator.select(
            [make_detection(300, 100)],
            tracker,
            640,
            480,
        )

        self.assertIsNone(accepted)

    def test_accepts_nearest_candidate_inside_gate(self):
        associator = TopTemporalAssociator(gate_radius=120)
        tracker = make_tracker_with_detection()

        accepted = associator.select(
            [
                make_detection(350, 360, 0.95),
                make_detection(270, 360, 0.6),
            ],
            tracker,
            640,
            480,
        )

        np.testing.assert_allclose(
            accepted.center,
            [270.0, 360.0],
        )

    def test_uninitialized_tracker_requires_three_consistent_frames(self):
        associator = TopTemporalAssociator(reacquire_frames=3)
        tracker = StableCenterTracker(0.7, 1, 2, 0.8)

        first = associator.select(
            [make_detection(260, 360)],
            tracker,
            640,
            480,
        )
        second = associator.select(
            [make_detection(265, 355)],
            tracker,
            640,
            480,
        )
        third = associator.select(
            [make_detection(255, 365, 0.7)],
            tracker,
            640,
            480,
        )

        self.assertIsNone(first)
        self.assertIsNone(second)
        np.testing.assert_allclose(
            third.center,
            [260.0, 360.0],
        )
        self.assertAlmostEqual(third.confidence, 0.7)

    def test_single_far_candidate_does_not_reacquire(self):
        associator = TopTemporalAssociator(reacquire_frames=3)
        tracker = make_tracker_with_detection()
        for _ in range(3):
            tracker.update(None, 0.0, 640, 480)

        accepted = associator.select(
            [make_detection(450, 350)],
            tracker,
            640,
            480,
        )

        self.assertIsNone(accepted)

    def test_three_consistent_far_candidates_reacquire(self):
        associator = TopTemporalAssociator(
            gate_radius=120,
            reacquire_frames=3,
            reacquire_radius=50,
        )
        tracker = make_tracker_with_detection()
        for _ in range(3):
            tracker.update(None, 0.0, 640, 480)

        first = associator.select(
            [make_detection(450, 350)],
            tracker,
            640,
            480,
        )
        second = associator.select(
            [make_detection(460, 355)],
            tracker,
            640,
            480,
        )
        third = associator.select(
            [make_detection(455, 345, 0.7)],
            tracker,
            640,
            480,
        )

        self.assertIsNone(first)
        self.assertIsNone(second)
        np.testing.assert_allclose(
            third.center,
            [455.0, 350.0],
        )
        self.assertTrue(third.reset_tracking)

    def test_inconsistent_pending_candidate_restarts_count(self):
        associator = TopTemporalAssociator(
            reacquire_frames=3,
            reacquire_radius=50,
        )
        tracker = make_tracker_with_detection()
        for _ in range(3):
            tracker.update(None, 0.0, 640, 480)

        associator.select(
            [make_detection(450, 350)],
            tracker,
            640,
            480,
        )
        associator.select(
            [make_detection(580, 350)],
            tracker,
            640,
            480,
        )
        accepted = associator.select(
            [make_detection(585, 350)],
            tracker,
            640,
            480,
        )

        self.assertIsNone(accepted)

    def test_near_candidate_clears_pending_and_takes_priority(self):
        associator = TopTemporalAssociator(
            gate_radius=120,
            reacquire_frames=3,
        )
        tracker = make_tracker_with_detection()
        for _ in range(3):
            tracker.update(None, 0.0, 640, 480)
        associator.select(
            [make_detection(450, 350)],
            tracker,
            640,
            480,
        )

        accepted = associator.select(
            [
                make_detection(455, 350, 0.95),
                make_detection(270, 360, 0.5),
            ],
            tracker,
            640,
            480,
        )

        np.testing.assert_allclose(
            accepted.center,
            [270.0, 360.0],
        )
        self.assertEqual(associator.pending_count, 0)


class SequenceDetector:
    def __init__(self, detections):
        self.detections = iter(detections)

    def detect(self, image):
        return next(self.detections)


class SequenceCandidateDetector:
    def __init__(self, detections):
        self.detections = iter(detections)

    def detect_all(self, image):
        result = next(self.detections)
        if isinstance(result, Exception):
            raise result
        return result


class CameraStreamGatingTest(unittest.TestCase):
    def test_pending_and_reacquisition_statuses_follow_gate(self):
        frames = 10
        source = np.zeros((frames, 48, 64, 3), dtype=np.uint8)
        roi = np.zeros_like(source)
        state = np.zeros((frames, 8), dtype=np.float32)
        center = np.zeros((frames, 2), dtype=np.float32)
        status = np.zeros(frames, dtype=np.uint8)
        confidence = np.zeros(frames, dtype=np.float32)
        detector = SequenceCandidateDetector(
            [
                [make_detection(26, 36, 0.6)],
                [make_detection(27, 36, 0.7)],
                [make_detection(28, 36, 0.8)],
                [make_detection(30, 10, 0.95)],
                [],
                [],
                [make_detection(50, 35, 0.6)],
                [make_detection(51, 35, 0.7)],
                [make_detection(52, 35, 0.8)],
                [],
            ]
        )
        tracker = StableCenterTracker(0.7, 1, 2, 0.8)
        associator = TopTemporalAssociator(
            gate_radius=12,
            reacquire_frames=3,
            reacquire_radius=5,
        )

        _process_camera_stream(
            source,
            roi,
            state,
            center,
            status,
            confidence,
            detector,
            tracker,
            roi_width=32,
            roi_height=24,
            associator=associator,
        )

        np.testing.assert_array_equal(
            status,
            [
                STATUS_LOST,
                STATUS_LOST,
                STATUS_DETECTED,
                STATUS_TRACKED,
                STATUS_TRACKED,
                STATUS_LOST,
                STATUS_LOST,
                STATUS_LOST,
                STATUS_DETECTED,
                STATUS_TRACKED,
            ],
        )
        np.testing.assert_allclose(
            confidence,
            [
                0.0,
                0.0,
                0.8,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.8,
                0.0,
            ],
        )
        np.testing.assert_allclose(
            center[2],
            [27.0, 36.0],
        )
        np.testing.assert_allclose(
            center[8],
            [51.0, 35.0],
        )
        np.testing.assert_allclose(
            center[9],
            [51.0, 35.0],
        )

    def test_detector_exception_breaks_pending_confirmation(self):
        frames = 5
        source = np.zeros((frames, 48, 64, 3), dtype=np.uint8)
        roi = np.zeros_like(source)
        state = np.zeros((frames, 8), dtype=np.float32)
        center = np.zeros((frames, 2), dtype=np.float32)
        status = np.zeros(frames, dtype=np.uint8)
        confidence = np.zeros(frames, dtype=np.float32)
        detector = SequenceCandidateDetector(
            [
                [make_detection(26, 36, 0.6)],
                RuntimeError("detector unavailable"),
                [make_detection(26, 36, 0.7)],
                [make_detection(26, 36, 0.8)],
                [make_detection(26, 36, 0.9)],
            ]
        )

        _process_camera_stream(
            source,
            roi,
            state,
            center,
            status,
            confidence,
            detector,
            StableCenterTracker(0.7, 1, 2, 0.8),
            roi_width=32,
            roi_height=24,
            associator=TopTemporalAssociator(
                gate_radius=12,
                reacquire_frames=3,
                reacquire_radius=5,
            ),
        )

        np.testing.assert_array_equal(
            status,
            [
                STATUS_LOST,
                STATUS_LOST,
                STATUS_LOST,
                STATUS_LOST,
                STATUS_DETECTED,
            ],
        )


class HDF5EpisodeProcessingTest(unittest.TestCase):
    def _write_episode(self, path, frames=4, angle_frames=None):
        if angle_frames is None:
            angle_frames = frames
        top = np.zeros((frames, 6, 8, 3), dtype=np.uint8)
        wrist = np.zeros((angle_frames, 6, 8, 3), dtype=np.uint8)
        for index in range(frames):
            top[index] = index * 10
        for index in range(angle_frames):
            wrist[index] = index * 20
        with h5py.File(path, "w") as root:
            root.attrs["sim"] = False
            obs = root.create_group("observations")
            images = obs.create_group("images")
            images.create_dataset("top", data=top)
            images.create_dataset("angle", data=wrist)
            obs.create_dataset(
                "qpos",
                data=np.ones((frames, 7), dtype=np.float32),
            )
            root.create_dataset(
                "action",
                data=np.ones((frames, 7), dtype=np.float32),
            )

    def _add_existing_roi(self, path):
        with h5py.File(path, "r+") as root:
            images = root["/observations/images"]
            top_length, height, width, channels = images["top"].shape
            wrist_length = images["angle"].shape[0]
            images.create_dataset(
                "top_roi",
                data=np.full(
                    (top_length, height, width, channels),
                    11,
                    dtype=np.uint8,
                ),
            )
            images.create_dataset(
                "wrist_roi",
                data=np.full(
                    (wrist_length, height, width, channels),
                    22,
                    dtype=np.uint8,
                ),
            )
            roi = root.require_group("/observations/roi")
            for prefix, length, value in (
                ("top", top_length, 1),
                ("wrist", wrist_length, 2),
            ):
                roi.create_dataset(
                    f"{prefix}_roi_state",
                    data=np.full((length, 8), value, np.float32),
                )
                roi.create_dataset(
                    f"{prefix}_roi_center",
                    data=np.full((length, 2), value, np.float32),
                )
                roi.create_dataset(
                    f"{prefix}_roi_status",
                    data=np.full(length, value, np.uint8),
                )
                roi.create_dataset(
                    f"{prefix}_roi_conf",
                    data=np.full(length, value, np.float32),
                )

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
                roi_width=4,
                roi_height=2,
                alpha=0.7,
                short_missing=1,
                long_missing=2,
                velocity_decay=0.8,
            )

            self.assertEqual(source.read_bytes(), source_bytes)
            with h5py.File(output, "r") as root:
                self.assertEqual(
                    root["/observations/images/top_roi"].shape,
                    (4, 6, 8, 3),
                )
                self.assertEqual(
                    root["/observations/images/wrist_roi"].shape,
                    (4, 6, 8, 3),
                )
                self.assertTrue(
                    np.all(
                        root["/observations/images/top_roi"][1] == 10
                    )
                )
                self.assertTrue(
                    np.all(
                        root["/observations/images/wrist_roi"][1] == 20
                    )
                )
                self.assertEqual(
                    root["/observations/roi/top_roi_state"].shape,
                    (4, 8),
                )
                self.assertEqual(
                    root["/observations/roi/wrist_roi_state"].shape,
                    (4, 8),
                )
                self.assertEqual(
                    root["/observations/qpos"].shape,
                    (4, 7),
                )
                self.assertFalse(bool(root.attrs["sim"]))
            ratio_sum = sum(
                stats["top"][key]
                for key in (
                    "detected_ratio",
                    "tracked_ratio",
                    "lost_ratio",
                )
            )
            self.assertAlmostEqual(ratio_sum, 1.0)

    def test_camera_streams_with_different_lengths_are_processed_independently(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.hdf5"
            output = Path(tmpdir) / "output.hdf5"
            self._write_episode(source, frames=4, angle_frames=3)
            detections_4 = [
                Detection(np.array([4.0, 3.0], dtype=np.float32), 0.9)
            ] * 4
            detections_3 = detections_4[:3]

            process_episode(
                source,
                output,
                top_detector=SequenceDetector(detections_4),
                wrist_detector=SequenceDetector(detections_3),
                roi_width=4,
                roi_height=2,
                alpha=0.7,
                short_missing=1,
                long_missing=2,
                velocity_decay=0.8,
            )

            with h5py.File(output, "r") as root:
                self.assertEqual(
                    root["/observations/images/top_roi"].shape[0],
                    4,
                )
                self.assertEqual(
                    root["/observations/images/wrist_roi"].shape[0],
                    3,
                )
                self.assertEqual(
                    root["/observations/roi/top_roi_state"].shape,
                    (4, 8),
                )
                self.assertEqual(
                    root["/observations/roi/wrist_roi_state"].shape,
                    (3, 8),
                )

    def test_top_only_processing_preserves_wrist_and_original_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            episode = Path(tmpdir) / "episode.hdf5"
            self._write_episode(episode)
            self._add_existing_roi(episode)
            with h5py.File(episode, "r") as root:
                wrist_before = {
                    key: root[key][:]
                    for key in (
                        "/observations/images/wrist_roi",
                        "/observations/roi/wrist_roi_state",
                        "/observations/roi/wrist_roi_center",
                        "/observations/roi/wrist_roi_status",
                        "/observations/roi/wrist_roi_conf",
                    )
                }
                original_before = {
                    key: root[key][:]
                    for key in (
                        "/observations/images/top",
                        "/observations/images/angle",
                        "/observations/qpos",
                        "/action",
                    )
                }
                sim_before = bool(root.attrs["sim"])

            top_detector = SequenceCandidateDetector(
                [
                    [make_detection(4, 4, 0.7)],
                    [make_detection(4, 4, 0.8)],
                    [make_detection(4, 4, 0.9)],
                    [make_detection(4, 4, 0.9)],
                ]
            )
            stats = process_episode(
                episode,
                episode,
                top_detector=top_detector,
                wrist_detector=None,
                roi_width=4,
                roi_height=2,
                alpha=0.7,
                short_missing=1,
                long_missing=2,
                velocity_decay=0.8,
                top_associator=TopTemporalAssociator(
                    gate_radius=2,
                    reacquire_frames=3,
                    reacquire_radius=2,
                ),
                top_only=True,
            )

            self.assertEqual(set(stats), {"top"})
            with h5py.File(episode, "r") as root:
                self.assertFalse(
                    np.all(
                        root["/observations/images/top_roi"][:] == 11
                    )
                )
                for key, expected in wrist_before.items():
                    np.testing.assert_array_equal(
                        root[key][:],
                        expected,
                    )
                for key, expected in original_before.items():
                    np.testing.assert_array_equal(
                        root[key][:],
                        expected,
                    )
                self.assertEqual(bool(root.attrs["sim"]), sim_before)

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
                    roi_width=4,
                    roi_height=2,
                    alpha=0.7,
                    short_missing=1,
                    long_missing=2,
                    velocity_decay=0.8,
                )

            self.assertEqual(output.read_bytes(), b"keep-me")


class RunPathValidationTest(unittest.TestCase):
    def test_non_inplace_rejects_same_input_and_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            with self.assertRaises(ValueError):
                validate_run_paths(path, path, inplace=False)

    def test_inplace_uses_input_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            self.assertEqual(
                validate_run_paths(path, None, inplace=True),
                path.resolve(),
            )

    def test_cli_uses_separate_roi_width_and_height(self):
        args = parse_args(["--input_dir", "/tmp/input"])

        self.assertEqual(args.roi_width, 320)
        self.assertEqual(args.roi_height, 240)
        self.assertFalse(hasattr(args, "roi_size"))
        self.assertEqual(args.top_gate_radius, 120.0)
        self.assertEqual(args.top_reacquire_frames, 3)
        self.assertEqual(args.top_reacquire_radius, 50.0)
        self.assertEqual(args.top_workspace_x_min, 0.05)
        self.assertEqual(args.top_workspace_x_max, 0.95)
        self.assertEqual(args.top_workspace_y_min, 0.42)
        self.assertEqual(args.top_workspace_y_max, 0.98)
        self.assertFalse(args.top_only)

    def test_cli_rejects_invalid_top_gating_configuration(self):
        invalid_arguments = (
            ["--top_gate_radius", "0"],
            ["--top_reacquire_frames", "0"],
            ["--top_reacquire_radius", "-1"],
            [
                "--top_workspace_x_min",
                "0.5",
                "--top_workspace_x_max",
                "0.5",
            ],
            [
                "--top_workspace_y_min",
                "0.8",
                "--top_workspace_y_max",
                "0.2",
            ],
        )

        for extra_arguments in invalid_arguments:
            with self.subTest(arguments=extra_arguments):
                args = parse_args(
                    ["--input_dir", "/tmp/input"]
                    + extra_arguments
                )
                with self.assertRaises(ValueError):
                    _validate_numeric_args(args)


class DatasetCameraMappingTest(unittest.TestCase):
    def test_physical_camera_models_use_dataset_specific_keys(self):
        self.assertEqual(
            TOP_CAMERA_KEY,
            "/observations/images/top",
        )
        self.assertEqual(
            WRIST_CAMERA_KEY,
            "/observations/images/angle",
        )

    def test_episode_sort_key_has_one_comparable_type(self):
        self.assertEqual(
            _episode_sort_key(Path("episode_2.hdf5")),
            (0, 2),
        )
        self.assertEqual(
            _episode_sort_key(Path("episode_bad.hdf5")),
            (1, "episode_bad.hdf5"),
        )


if __name__ == "__main__":
    unittest.main()
