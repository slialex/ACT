# ROI-ACT Data Preprocessing Design

## 1. Goal

Implement a standalone preprocessing script:

`/home/franka3/Projects/ACT/scripts/preprocess_add_top_roi.py`

The script augments the existing ACT HDF5 dataset with stable ROI image streams and low-dimensional ROI tracking states. It does not modify the ACT backbone, transformer depth, action horizon, loss, or action representation.

Although the first ROI-ACT experiment may only consume `top_roi`, preprocessing generates both `top_roi` and `wrist_roi` so later experiments can use either view without rerunning detection.

Target dataset:

`/home/franka3/Projects/data/ACT_data/pick_human_brain_slice_2026_05_21`

## 2. Inputs

### 2.1 Image streams

The target dataset contains historical HDF5 labels that are reversed relative
to the physical cameras:

- Physical top camera: `/observations/images/angle`
- Physical wrist camera: `/observations/images/top`

This mapping was verified by contact-sheet inspection and a 2x2 cross-check of
both YOLO models against both HDF5 streams. Output names use physical meaning:
`top_roi` is generated from `angle`, and `wrist_roi` is generated from `top`.

The current dataset stores both streams as `[T, 480, 640, 3]` `uint8` arrays.

### 2.2 YOLO models

- Top sample detector:
  `/home/franka3/Projects/Yolo/runs/detect/top_finetune_1/weights/best.pt`
- Wrist sample detector:
  `/home/franka3/Projects/Yolo/runs/detect/wrist_finetune_v3_hard_mining/weights/best.pt`

Each detector:

- accepts only `class_id=0`;
- uses confidence threshold `0.25`;
- selects the highest-confidence valid box per frame.

### 2.3 Command-line arguments

The script accepts:

- `--input_dir`: directory containing `episode_*.hdf5`;
- `--output_dir`: destination directory;
- `--roi_width`: fixed crop width, default `320`;
- `--roi_height`: fixed crop height, default `240`;
- `--alpha`: detected-center EMA weight, default `0.7`;
- `--short_missing`: short missing-frame threshold, default `5`;
- `--long_missing`: lost threshold, default `15`;
- `--velocity_decay`: prediction velocity decay, default `0.8`;
- `--inplace`: explicitly allow modification of input files.

The two YOLO model paths and the two camera dataset keys are fixed constants in this experiment script. The script processes both camera streams in one run.

If `--inplace` is absent, `--output_dir` must differ from `--input_dir`. If `--inplace` is present, output is written to the source episode files.

## 3. Output Structure

For every episode, preserve all existing groups, datasets, and attributes, then create or replace only these ROI-owned datasets:

```text
/observations/images/top_roi
/observations/images/wrist_roi

/observations/roi/top_roi_state
/observations/roi/top_roi_center
/observations/roi/top_roi_status
/observations/roi/top_roi_conf

/observations/roi/wrist_roi_state
/observations/roi/wrist_roi_center
/observations/roi/wrist_roi_status
/observations/roi/wrist_roi_conf
```

Shapes and types:

| Dataset | Shape | Type |
|---|---:|---|
| `top_roi` | `[T_top, H_top, W_top, 3]` | `uint8` |
| `wrist_roi` | `[T_wrist, H_wrist, W_wrist, 3]` | `uint8` |
| `*_roi_state` | `[T, 8]` | `float32` |
| `*_roi_center` | `[T, 2]` | `float32` |
| `*_roi_status` | `[T]` | `uint8` |
| `*_roi_conf` | `[T]` | `float32` |

Status encoding:

- `0`: detected;
- `1`: tracked through missing detections;
- `2`: lost.

`*_roi_center` stores stable pixel coordinates `[cx, cy]`.

`*_roi_conf` stores the confidence of a detection made on the current frame. It is `0` for tracked and lost frames.

## 4. ROI State

Each ROI state is:

```text
[
  cx / W,
  cy / H,
  conf,
  vx / W,
  vy / H,
  is_detected,
  is_tracked,
  is_lost
]
```

Definitions:

- `cx`, `cy`: stable ROI center in source-image pixels;
- `vx`, `vy`: current tracker velocity in source-image pixels per frame;
- `conf`: current-frame YOLO confidence, otherwise `0`;
- status fields: one-hot representation of detected, tracked, or lost.

The top and wrist trackers normalize using their own source image width and height.

## 5. Stable Causal Tracking

Top and wrist views use independent tracker instances. Tracker state is never transferred between camera coordinate systems.

Each tracker stores:

```text
stable_center
velocity
missing_count
has_detected
```

### 5.1 Detection success

Let `detected_center` be the center of the highest-confidence valid box.

If this is the first successful detection:

```text
stable_center = detected_center
velocity = [0, 0]
```

Otherwise:

```text
predicted_center = previous_stable_center + previous_velocity
stable_center = alpha * detected_center
              + (1 - alpha) * predicted_center
velocity = stable_center - previous_stable_center
```

Then:

- clamp `stable_center` to image bounds;
- set `missing_count=0`;
- output detected status;
- output current YOLO confidence.

Using the predicted center in the EMA allows a reacquired detection to reconnect smoothly instead of forcing an immediate jump.

### 5.2 Missing detection, frames 1 through `long_missing`

For missed frames where the new `missing_count` is at most `long_missing`:

```text
missing_count += 1
stable_center = stable_center + velocity
velocity = velocity * velocity_decay
```

Then clamp the center to image bounds.

The output status is tracked and confidence is `0`.

`short_missing` is retained as a diagnostic boundary:

- frames `1..short_missing`: short prediction;
- frames `short_missing+1..long_missing`: decaying prediction.

Both ranges use status code `1` and `is_tracked=1`. This keeps the requested 8D state and three-state status encoding unchanged.

### 5.3 Missing detection beyond `long_missing`

Starting with missed frame `long_missing + 1`:

- keep the last predicted center fixed;
- set velocity to zero;
- continue increasing `missing_count` for diagnostics;
- output lost status;
- output confidence `0`.

The ROI does not jump back to the image center.

### 5.4 No detection has ever succeeded

Before the first valid detection:

- use image center `[W/2, H/2]`;
- use zero velocity and confidence;
- output lost status.

This preserves one ROI frame and one ROI state for every source frame.

## 6. ROI Crop Generation

For each source frame:

1. Use the stable center produced by the tracker.
2. Construct a fixed `roi_width x roi_height` crop around the center.
3. If the crop exceeds image boundaries, extend the source image with edge-replication padding.
4. Extract an exact `[roi_height, roi_width, 3]` crop.
5. Resize the crop back to the source stream's original `W x H`.
6. Preserve source channel ordering and output `uint8`.

For the first ROI-ACT experiment, both physical camera streams use a
`320 x 240` crop. Width and height remain separate CLI parameters so future
ablations can change the aspect ratio without changing code.

The script does not convert BGR to RGB or add ACT/ImageNet normalization. Those operations remain in the existing ACT data loader and policy.

## 7. HDF5 Safety

### 7.1 Non-inplace mode

For each episode:

1. Copy the complete source HDF5 file to a temporary file in `output_dir`.
2. Open the temporary copy in append mode.
3. Create or replace only ROI-owned datasets.
4. Flush and close the file.
5. Atomically rename the temporary file to the final episode path.

The source file remains unchanged.

### 7.2 Inplace mode

For each episode:

1. Create a temporary full-file copy beside the source file.
2. Add or replace ROI-owned datasets in the temporary copy.
3. Atomically replace the source only after successful completion.

This avoids leaving a partially processed source file after interruption.

### 7.3 Validation failures

An episode fails without replacing its destination if:

- either camera dataset is absent;
- either image stream is empty;
- image data is not rank 4 with three channels;
- generated ROI/state sequence lengths do not match source lengths;
- a write or final validation fails.

A per-frame YOLO inference exception is treated as a missing detection for that camera and frame. A YOLO model load failure terminates the entire run before any episode is modified.

## 8. Processing And Memory Behavior

Process images frame by frame rather than loading complete image streams into RAM.

Create chunked, compressed output datasets up front and write each generated ROI/state row incrementally. This keeps memory usage bounded for the full 198-episode dataset.

The two YOLO models are loaded once at process startup and reused across all episodes.

Top and wrist frames at the same index may be processed sequentially. Parallel GPU inference is outside the scope of this first experiment.

## 9. Reporting

After each episode, print separate top and wrist statistics:

- `detected_ratio`;
- `tracked_ratio`;
- `lost_ratio`;
- `mean_conf` over detected frames;
- ROI dataset shape.

Example:

```text
episode_0.hdf5
  top:   detected=0.91 tracked=0.07 lost=0.02 mean_conf=0.78 roi_shape=(753,480,640,3)
  wrist: detected=0.84 tracked=0.12 lost=0.04 mean_conf=0.71 roi_shape=(753,480,640,3)
```

At the end, print:

- total episodes discovered;
- successful episodes;
- failed episodes and error summaries.

## 10. Testing

### 10.1 Tracker unit tests

Cover:

- first detection initialization;
- consecutive detections and EMA smoothing;
- short missing-frame prediction;
- velocity decay;
- transition to lost after `long_missing`;
- fixed center and zero velocity while lost;
- smooth reacquisition after tracked/lost states;
- image-bound clamping;
- one-hot status fields.

### 10.2 Crop unit tests

Cover:

- centered crop;
- crop at each image edge and corner;
- exact edge-replication padding;
- output shape equals source shape;
- output dtype remains `uint8`.

### 10.3 HDF5 integration tests

Using a small synthetic episode:

- preserve original datasets and attributes;
- create all top and wrist ROI datasets;
- preserve source sequence length;
- verify non-inplace mode does not modify the source;
- verify rerunning replaces only ROI-owned datasets;
- verify a failed episode does not leave a final partial output.

### 10.4 Dataset smoke test

Before batch processing:

1. Run only `episode_0.hdf5`.
2. Save a small contact sheet of sampled top/wrist source and ROI frames outside the HDF5.
3. Inspect ROI stability across detections, missing detections, and image boundaries.
4. Confirm each ROI/state stream matches its own source camera length.
5. Confirm all reported ratios sum to one per camera.

## 11. Acceptance Criteria

- All original HDF5 data remains unchanged.
- Both ROI streams and both ROI state groups are generated in one run.
- Every ROI/state sequence has exactly the same frame count as its source camera.
- Temporary detection loss does not cause ROI jumps or missing output frames.
- Long detection loss freezes the final predicted center and marks the state lost.
- Initial missing detections use the image center and lost status.
- ROI crop uses the configured width and height exactly before resizing.
- ROI crop output preserves source resolution and `uint8` type.
- Episode-level statistics are printed for both cameras.
- The script passes unit and integration tests before processing the full dataset.

## 12. Out Of Scope

- Modifying ACT model architecture or training code;
- adding `roi_state` to the ACT loader/model;
- training the ROI-ACT experiment;
- online Receiver ROI generation;
- cross-camera geometric tracking;
- bidirectional smoothing using future frames;
- changing image resolution, action targets, losses, or action horizon.
