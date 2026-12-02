# Parking Space Detector v2.0

## Overview

Computer vision demo for monitoring parking spaces in (near) real time. Uses YOLOv8 via Ultralytics for detection and polygon–rectangle overlap to label each space as free, occupied, or intermediate states. Supports drawing, editing, and deleting spaces from the GUI.

> **Note:** The maintained entry point is `src/parking_detector.py`. Older filenames mentioned in legacy docs may differ.

## Features

- Vehicle and general-object detection with YOLOv8
- Interactive four-point polygons per parking space
- Edit and delete modes with on-screen feedback
- JSON save/load for parking layouts
- Debug mode to extend which COCO classes are tracked
- Live overlay with colors per occupancy state

## Requirements

- Python 3.10+ (3.11 recommended)
- NVIDIA GPU optional (CUDA speeds up inference)
- OpenCV 4.x
- 4 GB+ RAM

Install dependencies:

```bash
pip install -r requirements.txt
```

## Installation

```bash
git clone <your-repo-url>
cd Park_space_detector_Yolov8
pip install -r requirements.txt
```

The `yolov8n.pt` weights are downloaded automatically on first Ultralytics run if missing.

## Usage

```bash
python src/parking_detector.py --video /path/to/video.mp4
python src/parking_detector.py --video 0  # webcam
```

Alternatively, set `video` in `config/settings.json`. CLI options `--video`, `--config`, `--model`, and `--device` override config values; a source is mandatory.

## Operating modes

### 1. Normal (default)

Click four corners per space. After the fourth click the polygon is stored.

### 2. Edit (`E`)

Click inside a space to select it, then click four new corners to replace it.

### 3. Delete (`R`)

Click inside a space to remove it.

### 4. Debug (`D`)

All detections are drawn. Click a detection to append its class id to `tracked_objects` (useful when tuning filtered mode).

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `D` | Toggle debug mode |
| `E` | Toggle edit mode |
| `R` | Toggle delete mode |
| `U` | Toggle universal vs. filtered classes |
| `S` | Save current config and `data/parking_spaces.json` |
| `C` | Reset modes and internal trackers |
| `Q` | Quit |

## Data format

`data/parking_spaces.json` is a JSON array of quadrilaterals:

```json
[
  [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
  [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
]
```

## Algorithm sketch

1. Load YOLO weights and any saved polygons; open the video capture.
2. Each frame: run detection, optionally filter by class list.
3. For each parking polygon, compute convex intersection with each detection box; take the max overlap / polygon area ratio.
4. Compare ratios to `occupancy_threshold` and `uncertainty_threshold` (see main README / detailed docs).
5. Draw polygons and HUD text.

## Performance tips

- Prefer `yolov8n.pt` on CPU or low-end GPUs; use larger weights only if needed.
- Lower input resolution increases FPS.
- Tune `occupancy_threshold` for your camera angle and line markings.

## Troubleshooting

- **CUDA errors:** set `"force_cpu": true` or `"device": "cpu"` in `config/settings.json`.
- **Low FPS:** smaller model, smaller frame size, or GPU.
- **False occupancy:** raise `occupancy_threshold` or improve camera placement.
- **Mouse clicks ignored:** focus the OpenCV window; click over the video area.

## License

Apache License 2.0 — see the [`LICENSE`](LICENSE) file.

## Version history

v2.0 — Editing, deletion, uncertainty timing, frequent-detection handling, and centralized JSON settings.

---

**Tip:** Good lighting and minimal occlusion keep overlap-based occupancy reliable.
