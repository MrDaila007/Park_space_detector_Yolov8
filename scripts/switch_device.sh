#!/bin/bash

# Parking Detector v2.0 - switch inference device (CPU/CUDA/auto)
# Author: DanilaE
# Version: 2.0

echo "🔧 Parking Detector v2.0 - Device switch"
echo "========================================"

# Argument check
if [ $# -eq 0 ]; then
    echo "Usage: $0 [cpu|cuda|auto]"
    echo ""
    echo "Modes:"
    echo "  cpu  - Force CPU"
    echo "  cuda - Force CUDA"
    echo "  auto - Auto-detect (default)"
    exit 1
fi

MODE=$1
CONFIG_FILE="../config/settings.json"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Configuration file not found: $CONFIG_FILE"
    exit 1
fi

cp "$CONFIG_FILE" "${CONFIG_FILE}.backup"
echo "💾 Backup saved: ${CONFIG_FILE}.backup"

case $MODE in
    "cpu")
        echo "🖥️ Switching to CPU..."
        python3 -c "
import json
with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)
config['force_cpu'] = True
config['device'] = 'cpu'
with open('$CONFIG_FILE', 'w') as f:
    json.dump(config, f, indent=2)
print('✅ Configuration updated for CPU')
"
        ;;
    "cuda")
        echo "🎮 Switching to CUDA..."
        python3 -c "
import json
with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)
config['force_cpu'] = False
config['device'] = 'cuda'
with open('$CONFIG_FILE', 'w') as f:
    json.dump(config, f, indent=2)
print('✅ Configuration updated for CUDA')
"
        ;;
    "auto")
        echo "🤖 Switching to auto mode..."
        python3 -c "
import json
with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)
config['force_cpu'] = False
config['device'] = 'auto'
with open('$CONFIG_FILE', 'w') as f:
    json.dump(config, f, indent=2)
print('✅ Configuration updated for auto device selection')
"
        ;;
    *)
        echo "❌ Unknown mode: $MODE"
        echo "Valid modes: cpu, cuda, auto"
        exit 1
        ;;
esac

echo ""
echo "🎉 Done!"
echo "📋 Current settings:"
cat "$CONFIG_FILE" | grep -E "(force_cpu|device)"
echo ""
echo "🚀 Run: cd ../src && python3 parking_detector.py"
