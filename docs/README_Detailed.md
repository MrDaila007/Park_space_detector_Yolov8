# Parking Detector v2.0 — Detailed documentation

## Table of contents

1. [System overview](#system-overview)
2. [Architecture](#architecture)
3. [Installation and setup](#installation-and-setup)
4. [Usage](#usage)
5. [API reference](#api-reference)
6. [Configuration](#configuration)
7. [Troubleshooting](#troubleshooting)
8. [Usage examples](#usage-examples)

## System overview

### Capabilities

Parking Detector v2.0 is a computer vision application for monitoring parking spaces in real time. It uses YOLO (Ultralytics YOLOv8) for object detection and overlap-based rules (with optional uncertainty timing and repeated-partial-overlap detection) to classify each configured polygon.

#### Highlights

- **Universal or filtered detection** — all classes or a configured COCO subset
- **Interactive management** — create, edit, and delete spaces from the UI
- **Uncertainty handling** — partial overlap bands and dwell timers
- **Time tracking** — approximate free vs. occupied dwell on the overlay
- **JSON-driven settings** — thresholds and device flags without code changes

### Technical notes

- **Detector:** YOLOv8 n/s/m (default bundle uses nano)
- **Video:** MP4, AVI, RTSP, USB cameras, typical OpenCV sources
- **Resolution:** Any; performance scales with pixel count
- **Throughput:** Highly hardware-dependent; GPU often needed for HD @ 30 FPS

## Architecture

### Pipeline

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Video Input   │───▶│  YOLO Detector  │───▶│  Object Filter  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Visualization  │◀───│  State Manager  │◀───│  Space Analyzer │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                       ┌─────────────────┐
                       │  Time Tracker   │
                       └─────────────────┘
```

### Modules

- `parking_detector.py` — CLI, YOLO inference, video lifecycle, and OpenCV rendering
- `parking_geometry.py` — convex-polygon validation and detection overlap
- `parking_state.py` — UUID-keyed occupancy states, repeated-entry history, and monotonic timers
- `parking_interaction.py` — parking-space UUIDs and create/edit/delete mouse modes
- `parking_config.py` — validated settings and atomic JSON persistence

### Frame loop

1. **Grab frame** through `VideoReader` (`cv2.VideoCapture` internally)
2. **Detect objects** with YOLO
3. **Filter classes** when `universal_detection` is false
4. **Intersect** each detection box with each parking polygon (`cv2.intersectConvexConvex`)
5. **Classify state** from overlap ratios and timers
6. **Update timers** and optional statistics
7. **Render** polygons and HUD

## Installation and setup

### Requirements

**Minimum**

- Python 3.10+
- 4 GB RAM
- OpenCV 4.x
- ~2 GB free disk (weights + dependencies)

**Recommended**

- Python 3.11 recommended
- 8 GB+ RAM
- NVIDIA GPU with a working CUDA stack
- SSD

**Devices**

- **CPU:** Always supported; slower on HD video
- **CUDA:** Used when available and not forced off
- **Auto:** `get_device()` picks CUDA after a quick sanity check, else CPU

### Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`scripts/install.sh` provides the same setup interactively and uses paths relative to its own location, so it can be launched from any working directory.

### First-time setup

1. YOLO weights download when Ultralytics first needs them.
2. `config/settings.json` is created on first run if missing (see `load_config` in code).
3. Pass `--video` or set the config field `video`; there is intentionally no hard-coded fallback source.

## Usage

### Run

```bash
python src/parking_detector.py --video /path/to/video.mp4
python src/parking_detector.py --video 0 --device cpu
python src/parking_detector.py --video rtsp://camera/stream --model models/yolov8n.pt
```

Options are `--video`, `--config`, `--model`, and `--device {auto,cpu,cuda}`. CLI values override config. The default config is `config/settings.json`, and the default model is `models/yolov8n.pt`. A numeric video string such as `"0"` is converted to a camera index. If neither CLI nor config supplies a source, argparse reports the problem.

Files loop at EOF. Camera/network sources do not seek to frame zero: read/open failures trigger at most three reconnects with exponential backoff. `main()` returns `0` on normal exit and `1` on managed runtime failures; captures and OpenCV windows are cleaned up in `finally`.

### Create spaces

1. Start the app and wait until frames appear.
2. Click four corners for each parking polygon.
3. Press `S` to atomically save both `data/parking_spaces.json` and the active config.

Only finite, non-degenerate convex quadrilaterals are accepted. Invalid saved polygons are skipped with a warning; invalid new polygons are not added.

### Edit spaces

1. Press `E`.
2. Click inside the polygon to edit.
3. Click four new corners.
4. Press `S` to save.

### Delete spaces

1. Press `R`.
2. Click inside polygons to remove them.
3. Press `S` to save.

## API reference

### `format_time(seconds)`

Formats a duration for the HUD.

**Parameters**

- `seconds` (float): duration in seconds

**Returns**

- `str`: compact label (`45s`, `2.5m`, `1.0h`, …)

**Examples**

```python
format_time(45)      # "45s"
format_time(150)     # "2.5m"
format_time(3600)    # "1.0h"
format_time(90000)   # "1d 1.0h"
```

### `check_frequent_detections(space_id, current_time, threshold, window)`

Low-level timestamp counter used by the compatibility API. `ParkingStateManager` calls this transition logic only when a space enters the partial-overlap band; continuous partial overlap does not add hits. Event timestamps remain across exits until they leave the sliding window.

**Parameters**

- `space_id` (str | int): stable runtime space identifier (UUID in the application)
- `current_time` (float): current monotonic timestamp
- `threshold` (int): minimum hit count
- `window` (float): window length in seconds

**Returns**

- `bool`

### `check_parking_spaces(...)`

Core occupancy classification for all polygons in one frame.

**Parameters**

- `parking_spaces` (list): list of 4-point polygons
- `detections` (array-like): rows `[x1, y1, x2, y2, conf, cls]`
- `tracked_objects` (list): COCO ids used when not universal
- `threshold` (float): occupied overlap ratio
- `uncertainty_threshold` (float): lower bound for uncertain band
- `universal_detection` (bool): all classes vs. filtered
- `uncertainty_tracking` (dict): mutable uncertain-state map
- `uncertainty_time_threshold` (float): seconds for “probably occupied”
- `free_time_tracking` (dict): mutable free-time stats
- `occupied_time_tracking` (dict): mutable occupied-time stats
- `frequent_detection_threshold` (int): required repeated partial-overlap entries
- `frequent_detection_window` (float): window for those entries (seconds)
- `space_ids` (optional list): stable identifiers corresponding to `parking_spaces`; the application supplies UUIDs, while the compatibility default uses list indices

**Returns**

- `list`: per-space state strings (`'free'`, `'occupied'`, `'uncertain'`, …)

### Runtime and config helpers

- `main(argv=None)` — parse CLI, run the application, and return a process-style status code
- `VideoReader(source, ...)` — file looping and bounded stream reconnects
- `validate_config(config)` — raise `ConfigError` for invalid types or ranges
- `save_config(config, file)` — atomically write UTF-8 JSON settings using a temp file and `os.replace`
- `load_config(file)` — read and validate settings, merging missing fields with defaults
- `save_parking_spaces(spaces, file)` — atomically write UTF-8 JSON polygons
- `load_parking_spaces(file)` — read polygons, returning `[]` only when the file is absent

## Configuration

### `config/settings.json`

```json
{
  "video": null,
  "model": null,
  "universal_detection": true,
  "occupancy_threshold": 0.6,
  "uncertainty_threshold": 0.3,
  "confidence_threshold": 0.25,
  "uncertainty_time_threshold": 3.0,
  "frequent_detection_threshold": 10,
  "frequent_detection_window": 10.0,
  "tracked_objects": [2, 67],
  "force_cpu": false,
  "device": "auto"
}
```

### Parameter reference

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `video` | string/int/null | null | File, URL, camera index, or CLI-supplied source |
| `model` | string/null | null | Weights path; null uses `models/yolov8n.pt` |
| `universal_detection` | bool | true | Use all classes vs. `tracked_objects` only |
| `occupancy_threshold` | float | 0.6 | Occupied if overlap / area ≥ this |
| `uncertainty_threshold` | float | 0.3 | Partial-overlap band starts here; must not exceed occupancy threshold |
| `confidence_threshold` | float | 0.25 | YOLO inference confidence filter, from 0 through 1 |
| `uncertainty_time_threshold` | float | 3.0 | Positive seconds before uncertain → probably occupied |
| `frequent_detection_threshold` | int | 10 | Positive count of repeated entries into partial overlap |
| `frequent_detection_window` | float | 10.0 | Positive window (seconds) for those repeated entries |
| `tracked_objects` | list | [2, 67] | Non-negative integer COCO ids when filtered mode is on |
| `force_cpu` | bool | false | Force CPU regardless of CUDA availability |
| `device` | string | auto | One of `auto`, `cpu`, `cuda` |

Validation enforces `0 <= uncertainty_threshold <= occupancy_threshold <= 1`, confidence in `[0, 1]`, positive timing/window/count values, valid devices, and integer tracked class IDs.

### Video source

```bash
python src/parking_detector.py --video /path/to/video.mp4
python src/parking_detector.py --video 0
python src/parking_detector.py --video http://192.168.1.100:8080/video
python src/parking_detector.py --video rtsp://camera/stream
```

The same values can be assigned to `video` in JSON. CLI `--video` takes precedence.

### Device selection

**Auto (recommended)**

```json
{
  "device": "auto",
  "force_cpu": false
}
```

**CPU only**

```json
{
  "device": "cpu",
  "force_cpu": true
}
```

**CUDA**

```json
{
  "device": "cuda",
  "force_cpu": false
}
```

### Relative performance (indicative)

| Device | Typical FPS | Notes |
|--------|-------------|--------|
| CPU | 5–15 on 640p, nano model | Varies by CPU |
| CUDA | Often 30+ on mid-range GPUs | Depends on model and resolution |
| Auto | Best available | Falls back cleanly |

## Troubleshooting

### CUDA out of memory

```
RuntimeError: CUDA out of memory
```

**Mitigations**

- Lower capture resolution or resize frames before inference.
- Use `yolov8n.pt` instead of larger weights.
- Close other GPU processes.

### Low FPS

- Use the nano model.
- Reduce resolution.
- Enable CUDA and verify `nvidia-smi` shows the process.

### Unstable occupancy

- Tune `occupancy_threshold` (try 0.5–0.7).
- Adjust `uncertainty_threshold` and timing fields.
- Improve lighting and camera stability.

### Mouse / polygon issues

- Click inside the OpenCV window on top of the video.
- Toggle modes with `C` if state gets stuck.

### Logs and debug

Press `D` to draw all boxes and class names; click detections to append classes to `tracked_objects`.

Quick inspection in Python (after loading the same globals as the app):

```python
print(f"Detection mode: {'Universal' if universal_detection else 'Filtered'}")
print(f"Occupancy threshold: {occupancy_threshold}")
print(f"Tracked objects: {tracked_objects}")
```

## Usage examples

### Example 1: Outdoor lot (cars only)

```python
config = {
    "universal_detection": False,
    "occupancy_threshold": 0.7,
    "uncertainty_threshold": 0.4,
    "uncertainty_time_threshold": 5.0,
    "frequent_detection_threshold": 8,
    "frequent_detection_window": 8.0,
    "tracked_objects": [2, 3, 5, 7]  # car, motorcycle, bus, truck
}
```

### Example 2: Sensitive universal mode

```python
config = {
    "universal_detection": True,
    "occupancy_threshold": 0.5,
    "uncertainty_threshold": 0.2,
    "uncertainty_time_threshold": 2.0,
    "frequent_detection_threshold": 5,
    "frequent_detection_window": 5.0,
    "tracked_objects": []
}
```

### Example 3: Conservative occupancy

```python
config = {
    "universal_detection": False,
    "occupancy_threshold": 0.8,
    "uncertainty_threshold": 0.5,
    "uncertainty_time_threshold": 10.0,
    "frequent_detection_threshold": 15,
    "frequent_detection_window": 15.0,
    "tracked_objects": [2]
}
```

## Performance tuning

### Throughput-first

- `yolov8n.pt`
- ~640×480 input
- CUDA on

### Accuracy-first

- `yolov8s` / `yolov8m`
- 720p+ if GPU allows
- Careful threshold tuning

### Balanced

- Nano model + ~800×600 + CUDA

The on-screen HUD summarizes counts and timing; for deep profiling use external tools (e.g. NVIDIA Nsight, simple frame timers).

## License

Apache License 2.0 — see the [`LICENSE`](../LICENSE) file in the repository root.

## Support

1. Read the [Troubleshooting](#troubleshooting) section.
2. Review usage examples above.
3. Open an issue on the project repository.

---

**Documentation version:** 2.0  
**Last updated:** 2026  
**Maintainer:** DanilaE
