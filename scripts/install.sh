#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "Parking Detector v2.0 - Setup"
echo "============================="

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: $PYTHON_BIN not found. Install Python 3.10 or newer." >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))'; then
    echo "Error: Python 3.10 or newer is required (Python 3.11 recommended)." >&2
    exit 1
fi

if [[ ! -f "$PROJECT_ROOT/requirements.txt" ]]; then
    echo "Error: requirements file not found: $PROJECT_ROOT/requirements.txt" >&2
    exit 1
fi

if [[ -t 0 ]]; then
    read -r -p "Create a virtual environment in $PROJECT_ROOT/.venv? (y/N): " create_venv
else
    create_venv="n"
fi

if [[ "$create_venv" == "y" || "$create_venv" == "Y" ]]; then
    "$PYTHON_BIN" -m venv "$PROJECT_ROOT/.venv"
    PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
    echo "Virtual environment created. Activate it later with:"
    echo "  source $PROJECT_ROOT/.venv/bin/activate"
fi

if ! "$PYTHON_BIN" -m pip --version >/dev/null 2>&1; then
    echo "Error: pip is unavailable for $PYTHON_BIN. Install pip or recreate the virtual environment." >&2
    exit 1
fi

"$PYTHON_BIN" -m pip install -r "$PROJECT_ROOT/requirements.txt"

mkdir -p "$PROJECT_ROOT/config" "$PROJECT_ROOT/data" "$PROJECT_ROOT/models" \
    "$PROJECT_ROOT/docs" "$PROJECT_ROOT/examples" "$PROJECT_ROOT/scripts"

if [[ ! -f "$PROJECT_ROOT/config/settings.json" ]]; then
    cat > "$PROJECT_ROOT/config/settings.json" <<'EOF'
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
EOF
fi

if [[ ! -f "$PROJECT_ROOT/data/parking_spaces.json" ]]; then
    echo "[]" > "$PROJECT_ROOT/data/parking_spaces.json"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
else
    echo "No NVIDIA GPU detected; CPU inference remains available."
fi

echo
echo "Setup finished successfully."
echo "Run from any directory:"
echo "  $PYTHON_BIN $PROJECT_ROOT/src/parking_detector.py --video /path/to/video.mp4"
echo "For a camera, use --video 0. Press S to save both config and parking spaces."
echo "Documentation: $PROJECT_ROOT/docs/README_Detailed.md"
