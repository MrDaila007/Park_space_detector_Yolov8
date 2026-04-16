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

Parking Detector v2.0 is a computer vision application for monitoring parking spaces in real time. It uses YOLO (Ultralytics YOLOv8) for object detection and overlap-based rules (with optional uncertainty timing and frequent-hit logic) to classify each configured polygon.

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

### Frame loop

1. **Grab frame** from `cv2.VideoCapture`
2. **Detect objects** with YOLO
3. **Filter classes** when `universal_detection` is false
4. **Intersect** each detection box with each parking polygon (`cv2.intersectConvexConvex`)
5. **Classify state** from overlap ratios and timers
6. **Update timers** and optional statistics
7. **Render** polygons and HUD

## Installation and setup

### Requirements

**Minimum**

- Python 3.8+
- 4 GB RAM
- OpenCV 4.x
- ~2 GB free disk (weights + dependencies)

**Recommended**

- Python 3.9+
- 8 GB+ RAM
- NVIDIA GPU with a working CUDA stack
- SSD

**Devices**

- **CPU:** Always supported; slower on HD video
- **CUDA:** Used when available and not forced off
- **Auto:** `get_device()` picks CUDA after a quick sanity check, else CPU

### Install dependencies

```bash
pip install -r requirements.txt

# Or manually
pip install opencv-python numpy ultralytics torch torchvision Pillow
```

### First-time setup

1. YOLO weights download when Ultralytics first needs them.
2. `config/settings.json` is created on first run if missing (see `load_config` in code).
3. Set `video_path` in `src/parking_detector.py`.

## Usage

### Run

```bash
cd src
python parking_detector.py
```

### Create spaces

1. Start the app and wait until frames appear.
2. Click four corners for each parking polygon.
3. Press `S` to save to `data/parking_spaces.json`.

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

### `check_frequent_detections(space_idx, current_time, threshold, window)`

Returns whether a space has accumulated enough timestamps inside the sliding window.

**Parameters**

- `space_idx` (int): parking space index
- `current_time` (float): current time (e.g. `time.time()`)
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
- `frequent_detection_threshold` (int): frequent-hit count
- `frequent_detection_window` (float): frequent-hit window (seconds)

**Returns**

- `list`: per-space state strings (`'free'`, `'occupied'`, `'uncertain'`, …)

### Config helpers

- `save_config(config, file)` — write JSON settings
- `load_config(file)` — read or create defaults
- `save_parking_spaces(spaces, file)` — write polygons
- `load_parking_spaces(file)` — read polygons

## Configuration

### `config/settings.json`

```json
{
  "universal_detection": true,
  "occupancy_threshold": 0.6,
  "uncertainty_threshold": 0.3,
  "uncertainty_time_threshold": 3.0,
  "frequent_detection_threshold": 10,
  "frequent_detection_window": 10.0,
  "tracked_objects": [2, 67]
}
```

### Parameter reference

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `universal_detection` | bool | true | Use all classes vs. `tracked_objects` only |
| `occupancy_threshold` | float | 0.6 | Occupied if overlap / area ≥ this |
| `uncertainty_threshold` | float | 0.3 | Uncertain band starts at this ratio |
| `uncertainty_time_threshold` | float | 3.0 | Seconds before uncertain → probably occupied |
| `frequent_detection_threshold` | int | 10 | Hits required in the window |
| `frequent_detection_window` | float | 10.0 | Window (seconds) for frequent hits |
| `tracked_objects` | list | [2, 67] | COCO ids when filtered mode is on |

### Video source (`src/parking_detector.py`)

```python
video_path = '/path/to/your/video.mp4'

video_path = 0  # first webcam

video_path = 'http://192.168.1.100:8080/video'

video_path = 'rtsp://user:password@ip:port/stream'
```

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
