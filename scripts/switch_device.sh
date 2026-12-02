#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="$PROJECT_ROOT/config/settings.json"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ $# -ne 1 || ! "$1" =~ ^(cpu|cuda|auto)$ ]]; then
    echo "Usage: $0 [cpu|cuda|auto]" >&2
    exit 2
fi

MODE="$1"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: $PYTHON_BIN not found." >&2
    exit 1
fi

if [[ ! -f "$CONFIG_FILE" || ! -r "$CONFIG_FILE" ]]; then
    echo "Error: configuration file not found or unreadable: $CONFIG_FILE" >&2
    exit 1
fi

cp -- "$CONFIG_FILE" "$CONFIG_FILE.backup"
echo "Backup saved: $CONFIG_FILE.backup"

"$PYTHON_BIN" - "$CONFIG_FILE" "$MODE" <<'PY'
import json
import os
import sys
import tempfile

path, mode = sys.argv[1:]
with open(path, "r", encoding="utf-8") as stream:
    config = json.load(stream)
if not isinstance(config, dict):
    raise ValueError("Configuration must be a JSON object")

config["force_cpu"] = mode == "cpu"
config["device"] = mode
directory = os.path.dirname(os.path.abspath(path))
descriptor, temporary_path = tempfile.mkstemp(dir=directory, prefix=".settings.", suffix=".tmp")
try:
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, path)
except Exception:
    try:
        os.unlink(temporary_path)
    except FileNotFoundError:
        pass
    raise

print(f"Device set to {mode}; force_cpu={str(config['force_cpu']).lower()}")
PY

echo "Run: $PYTHON_BIN $PROJECT_ROOT/src/parking_detector.py --video /path/to/video.mp4"
