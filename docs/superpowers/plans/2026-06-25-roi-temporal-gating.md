# ROI Temporal Gating Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add staged temporal association gating and top-only atomic regeneration so erroneous YOLO reacquisitions cannot move top ROI outside the task workspace.

**Architecture:** Keep `StableCenterTracker` responsible for smoothing and missing-frame prediction. Change the detector to expose all valid class-0 candidates, insert a focused `TopTemporalAssociator` that filters and associates candidates, and extend episode processing with a `top_only` path that replaces only top ROI datasets in an atomic temporary copy.

**Tech Stack:** Python 3, NumPy, OpenCV, h5py, Ultralytics YOLO, standard-library `unittest`.

**Execution environment:** `/home/franka3/miniconda3/envs/yolov8/bin/python`

---

## File Structure

- Modify: `scripts/preprocess_add_top_roi.py`
  - Add candidate extraction, top workspace filtering, staged temporal association, top-only processing, CLI parameters, and validation.
- Modify: `tests/test_roi_preprocessing.py`
  - Add unit tests for candidate extraction and the association state machine plus integration tests for top-only HDF5 replacement.
- Create: `artifacts/roi_temporal_gating_smoke_2026-06-25/`
  - Store smoke-test metrics and visual comparisons for the five audited episodes.
- Modify: `docs/roi_quality_audit_2026-06-24.md`
  - Append before/after smoke and full-dataset validation results.
- Modify: `SESSION.md`
  - Record implementation, validation, regeneration status, and next action.

### Task 1: Return All Valid YOLO Candidates

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Add failing candidate extraction tests**

Add imports for `select_detections`, then add tests asserting that every class-0 box at or above confidence `0.25` is returned in input order and low-confidence or non-class-0 boxes are omitted.

```python
detections = select_detections(
    boxes=np.array([
        [10, 20, 30, 40],
        [100, 120, 140, 180],
        [200, 220, 260, 280],
    ], dtype=np.float32),
    confidences=np.array([0.8, 0.95, 0.7], dtype=np.float32),
    classes=np.array([0, 1, 0], dtype=np.float32),
)
self.assertEqual(len(detections), 2)
np.testing.assert_allclose(detections[0].center, [20.0, 30.0])
np.testing.assert_allclose(detections[1].center, [230.0, 250.0])
```

- [ ] **Step 2: Run tests and verify RED**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.DetectionSelectionTest -v
```

Expected: import failure because `select_detections` does not exist.

- [ ] **Step 3: Implement candidate extraction**

Add `select_detections(...) -> list[Detection]`. Refactor `select_best_detection` to return the maximum-confidence item from that list. Add `YoloSampleDetector.detect_all(image)` and preserve `detect(image)` as the compatibility highest-confidence wrapper.

- [ ] **Step 4: Run detection tests and verify GREEN**

Run the Task 1 command. Expected: all detection selection tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "refactor: expose all ROI detection candidates"
```

### Task 2: Add the Top Temporal Association State Machine

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Add failing associator tests**

Create `TopTemporalAssociatorTest` covering:

- workspace-external candidates are rejected;
- the nearest candidate within 120 px is immediately accepted;
- a single far candidate after long lost is not accepted;
- three consecutive far candidates within 50 px reacquire at their mean center;
- an inconsistent pending candidate restarts confirmation;
- a near candidate takes priority over pending far candidates;
- uninitialized tracking also requires three stable frames.

- [ ] **Step 2: Run associator tests and verify RED**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.TopTemporalAssociatorTest -v
```

Expected: import failure because `TopTemporalAssociator` does not exist.

- [ ] **Step 3: Implement `TopTemporalAssociator`**

Use this public interface:

```python
class TopTemporalAssociator:
    def __init__(
        self,
        gate_radius=120.0,
        reacquire_frames=3,
        reacquire_radius=50.0,
        workspace=(0.05, 0.95, 0.42, 0.98),
    ):
        ...

    def select(self, candidates, tracker, width, height):
        ...
```

Rules:

- filter candidates by inclusive normalized workspace;
- immediate association uses distance to `tracker.center + tracker.velocity`;
- sort near candidates by `(distance, -confidence)`;
- far reacquisition is enabled only before first reliable detection or when `tracker.missing_count > tracker.long_missing`;
- pending chooses highest confidence initially, then the candidate nearest the latest pending center;
- empty or inconsistent pending input resets confirmation;
- confirmation returns mean center and latest confidence.

- [ ] **Step 4: Run associator and tracker tests**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.TopTemporalAssociatorTest \
  tests.test_roi_preprocessing.StableCenterTrackerTest -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: add staged top ROI temporal gating"
```

### Task 3: Integrate Gating Into Stream Processing

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Add failing stream integration test**

Use a sequence detector with `detect_all`. Assert:

- initial pending frames remain lost with confidence 0;
- the third consistent candidate becomes detected;
- a workspace-external candidate is treated as missing;
- after long lost, only the third consistent far candidate becomes detected.

- [ ] **Step 2: Run and verify RED**

Expected: `_process_camera_stream` has no associator and ignores `detect_all`.

- [ ] **Step 3: Add optional associator integration**

Change `_process_camera_stream(..., associator=None)`:

```python
if associator is None:
    detection = detector.detect(image)
else:
    candidates = detector.detect_all(image)
    detection = associator.select(candidates, tracker, width, height)
```

Detector exceptions are equivalent to no candidates. Pass an associator only for top; wrist keeps the compatibility path.

- [ ] **Step 4: Run all preprocessing tests**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: apply temporal gating to top ROI stream"
```

### Task 4: Add Atomic `--top_only` Regeneration

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Add failing HDF5 preservation test**

Create existing top/wrist ROI datasets with distinct sentinel values. Run `process_episode(..., top_only=True)` and assert top datasets changed while wrist ROI, original images, qpos, action, and root attributes remain equal.

- [ ] **Step 2: Run and verify RED**

Expected: `process_episode` rejects `top_only` or rewrites both streams.

- [ ] **Step 3: Implement stream selection**

Extend `process_episode` with `top_associator=None, top_only=False`. Build top-only or top+wrist stream tuples, create/replace only selected datasets, and validate only selected outputs before `os.replace`.

- [ ] **Step 4: Run HDF5 and full tests**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing.HDF5EpisodeProcessingTest -v
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: support atomic top-only ROI regeneration"
```

### Task 5: Add CLI Configuration And Validation

**Files:**
- Modify: `scripts/preprocess_add_top_roi.py`
- Modify: `tests/test_roi_preprocessing.py`

- [ ] **Step 1: Add failing CLI tests**

Assert defaults for gate radius 120, reacquire frames 3, reacquire radius 50, workspace `(0.05, 0.95, 0.42, 0.98)`, and `top_only=False`. Add invalid cases for non-positive radii, reacquire frames below 1, and workspace min greater than or equal to max.

- [ ] **Step 2: Run and verify RED**

Expected: CLI attributes do not exist.

- [ ] **Step 3: Implement CLI and batch wiring**

Add:

```text
--top_gate_radius 120
--top_reacquire_frames 3
--top_reacquire_radius 50
--top_workspace_x_min 0.05
--top_workspace_x_max 0.95
--top_workspace_y_min 0.42
--top_workspace_y_max 0.98
--top_only
```

Create a fresh associator per episode. Under `--top_only`, load only top YOLO. Print only streams present in returned stats.

- [ ] **Step 4: Run all tests**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/preprocess_add_top_roi.py tests/test_roi_preprocessing.py
git commit -m "feat: configure top ROI temporal gating"
```

### Task 6: Smoke-Test Five Audited Episodes

**Files:**
- Create: `artifacts/roi_temporal_gating_smoke_2026-06-25/`
- Modify: `docs/roi_quality_audit_2026-06-24.md`
- Modify: `SESSION.md`

- [ ] **Step 1: Copy episodes 139, 104, 197, 88, and 53 to a temporary smoke directory**

Do not modify the full ROI dataset.

- [ ] **Step 2: Run top-only regeneration**

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/franka3/miniconda3/envs/yolov8/bin/python \
  scripts/preprocess_add_top_roi.py \
  --input_dir <smoke_dir> \
  --inplace \
  --top_only
```

Expected: five successes, zero failures.

- [ ] **Step 3: Generate before/after metrics and images**

Report detected/tracked/lost ratios, accepted jumps above 100/200/300 px, accepted centers outside workspace, and contact sheets around formerly bad frames.

- [ ] **Step 4: Apply smoke acceptance gate**

Proceed only when accepted detections outside workspace are zero, known bad jumps disappear, and any remaining jump above 200 px is a visually valid three-frame cross-region reacquisition.

- [ ] **Step 5: Commit smoke evidence**

```bash
git add artifacts/roi_temporal_gating_smoke_2026-06-25 \
  docs/roi_quality_audit_2026-06-24.md SESSION.md
git commit -m "test: validate top ROI temporal gating"
```

### Task 7: Regenerate And Validate All Top ROI Data

**Files:**
- Modify in place: `/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21_roi/episode_*.hdf5`
- Modify: `docs/roi_quality_audit_2026-06-24.md`
- Modify: `SESSION.md`

- [ ] **Step 1: Record file count, disk space, and a new log path**

Use `preprocess_top_gated_2026-06-25.log`.

- [ ] **Step 2: Run full top-only regeneration**

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/franka3/miniconda3/envs/yolov8/bin/python -u \
  scripts/preprocess_add_top_roi.py \
  --input_dir /home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21_roi \
  --inplace \
  --top_only
```

Expected: `Done: total=198 success=198 failed=0`.

- [ ] **Step 3: Validate all HDF5 structures**

Check all top output lengths and shapes against `/observations/images/angle`, and verify wrist ROI remains present.

- [ ] **Step 4: Rerun quality audit**

Require zero accepted detections outside workspace, zero obvious workspace-external reacquisitions, and manual review of every accepted center jump above 200 px.

- [ ] **Step 5: Run final regression tests**

```bash
/home/franka3/miniconda3/envs/yolov8/bin/python -m unittest \
  tests.test_roi_preprocessing -v
```

Expected: all tests pass.

- [ ] **Step 6: Update documentation and commit**

Record before/after metrics, full log result, structural scan, and whether ACT loader work is unblocked.

