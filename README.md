# Parking Detector v2.0

## Overview

A computer vision app for real-time parking space monitoring. It uses YOLOv8 (Ultralytics) for object detection, polygon–object overlap for occupancy, optional uncertainty and “frequent hit” logic, and interactive tools to create, edit, and delete spaces.

## Features

- **Universal or class-filtered detection** — all COCO classes or a restricted list (e.g. vehicles only)
- **Interactive polygons** — click four corners per space; visual feedback while drawing
- **Edit and delete modes** — adjust or remove spaces without editing JSON by hand
- **Uncertainty and timing** — borderline overlap states and dwell time before “probably occupied”
- **Frequent detections** — flag repeated entries into the partial-overlap band within a time window
- **Free / occupied time stats** — rolling totals shown on the overlay
- **JSON configuration** — thresholds and device selection in `config/settings.json`
- **CPU / CUDA / auto** — configurable inference device

## Project layout

```
Park_space_detector_Yolov8/
├── src/
│   ├── parking_detector.py      # CLI, YOLO, video loop, and visualization
│   ├── parking_geometry.py      # Polygon validation and overlap calculation
│   ├── parking_state.py         # Occupancy transitions and timers
│   ├── parking_interaction.py   # UUID-based spaces and mouse modes
│   └── parking_config.py        # Validated, atomic JSON persistence
├── config/
│   └── settings.json            # Runtime settings
├── data/
│   └── parking_spaces.json      # Saved parking polygons
├── models/
│   └── yolov8n.pt               # YOLO weights (downloaded on first run)
├── docs/
│   └── README_Detailed.md       # Detailed documentation
├── examples/
│   └── *.png                    # Sample images
├── scripts/
│   ├── install.sh               # Setup helper
│   └── switch_device.sh         # Toggle CPU/CUDA/auto in config
├── tests/
│   ├── conftest.py              # Shared pytest fixtures
│   └── test_parking_detector.py # Unit tests
├── .github/workflows/ci.yml     # CI (pytest on Ubuntu)
├── requirements.txt
├── requirements-dev.txt         # pytest (local + CI)
├── pytest.ini
└── README.md
```

## Quick start

### 1. Install dependencies

Python 3.10+ is supported; Python 3.11 is recommended. A virtual environment keeps the installation isolated:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Run

```bash
python src/parking_detector.py --video /path/to/video.mp4
```

Use `--video 0` for the first camera, or an RTSP/HTTP URL for a network stream. The source must come from `--video` or the `video` field in the config; otherwise the CLI exits with an explanatory error.

All runtime options:

```text
--video SOURCE   Video file, stream URL, or camera index
--config PATH    Settings JSON (default: config/settings.json)
--model PATH     YOLO weights (default: models/yolov8n.pt)
--device DEVICE  auto, cpu, or cuda
```

CLI values override the corresponding config values. Local files loop at EOF. Cameras and network streams are never rewound; failed reads use a limited reconnect sequence with exponential backoff.

### Tests

```bash
python -m pip install -r requirements-dev.txt
pytest -v
```

Tests run on every push and pull request to `main` via GitHub Actions (see `.github/workflows/ci.yml`).

### 3. Video source in config

Instead of `--video`, set `video` in `config/settings.json`:

```json
{
  "video": "/path/to/video.mp4",
  "model": null
}
```

Use `0` for a camera or `"rtsp://camera/stream"` for a network stream. A `null` model selects the project default `models/yolov8n.pt`.

### 4. Device settings (`config/settings.json`)

**Auto (default):**

```json
{
  "device": "auto",
  "force_cpu": false
}
```

**Force CPU:**

```json
{
  "device": "cpu",
  "force_cpu": true
}
```

**Force CUDA:**

```json
{
  "device": "cuda",
  "force_cpu": false
}
```

## Controls

| Key | Action |
|-----|--------|
| `D` | Debug — click boxes to append their class IDs to `tracked_objects` |
| `E` | Edit — pick a space, then click four new corners |
| `R` | Delete — click a space to remove it |
| `U` | Toggle universal vs. cars-only (uses `tracked_objects` when off) |
| `S` | Atomically save both current config (including tracked classes/mode) and `data/parking_spaces.json` |
| `C` | Clear interaction modes and tracking caches |
| `Q` | Quit |

### Modes

1. **Normal** — click four corners per space; the polygon closes automatically after the fourth point.
2. **Edit (`E`)** — click inside a space to select it, then place four corners again.
3. **Delete (`R`)** — click inside a space to delete it.
4. **Debug (`D`)** — all detections drawn; click a box to track that class in debug-driven workflows.

Only finite, non-degenerate convex quadrilaterals are accepted. Invalid saved polygons are skipped with a warning; invalid edits leave the original coordinates unchanged.

## Configuration (`config/settings.json`)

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

| Field | Meaning |
|--------|---------|
| `video` | Video file, stream URL, camera index, or `null` when supplied by CLI |
| `model` | YOLO weights path, or `null` for `models/yolov8n.pt` |
| `universal_detection` | If `true`, use all detected classes; if `false`, only IDs in `tracked_objects` |
| `occupancy_threshold` | Min overlap ratio (0–1) for **occupied** |
| `uncertainty_threshold` | Lower bound for **uncertain** partial overlap; must not exceed occupancy threshold |
| `confidence_threshold` | YOLO confidence filter (0–1) |
| `uncertainty_time_threshold` | Positive seconds in uncertainty before **probably occupied** |
| `frequent_detection_threshold` | Positive count of repeated partial-overlap entries required for **frequent** |
| `frequent_detection_window` | Positive sliding window (seconds) for repeated entries |
| `tracked_objects` | Non-negative integer COCO class IDs when not in universal mode |
| `force_cpu` | Force CPU even if CUDA exists |
| `device` | `"auto"`, `"cuda"`, or `"cpu"` |

## Space states (overlay)

| State | Color (BGR-style intent) | Meaning |
|--------|---------------------------|---------|
| Free | Green | Below uncertainty threshold |
| Occupied | Red | Above occupancy threshold |
| Uncertain | Yellow | Partial overlap, still stabilizing |
| Probably occupied | Orange-red | Uncertain long enough |
| Frequent | Magenta | Repeated entries into partial overlap within a short window |

## Requirements

**Minimum:** Python 3.10+, 4 GB RAM, OpenCV-capable environment.

**Recommended:** Python 3.11, 8 GB+ RAM, NVIDIA GPU with CUDA for real-time HD streams.

## Setup script

```bash
chmod +x scripts/install.sh
./scripts/install.sh
```

## License

Apache License 2.0 — see the [`LICENSE`](LICENSE) file.

## Version

v2.0 — Interactive editing, uncertainty / timing, and frequent-detection handling.

---

**Tip:** Stable lighting and a fixed camera angle improve overlap-based occupancy. Calibrate thresholds (`occupancy_threshold`, `uncertainty_threshold`) for your scene.

## GitHub “About” metadata (copy-paste)

**Repository description** (short line for the GitHub About field):

> Real-time parking occupancy monitor with YOLOv8, OpenCV, interactive polygons, uncertainty timing, and JSON configuration.

**Suggested topics** (add under repository Settings → General → Topics):

`yolov8` `ultralytics` `opencv` `pytorch` `computer-vision` `object-detection` `parking-detection` `real-time` `deep-learning` `python`
