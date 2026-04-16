#!/bin/bash

# Parking Detector v2.0 - installation script
# Author: DanilaE
# Version: 2.0

echo "🚗 Parking Detector v2.0 - Setup"
echo "================================"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ python3 not found. Install Python 3.8+ and try again."
    exit 1
fi

# Check Python version
PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
REQUIRED_VERSION="3.8"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "❌ Python 3.8+ required; found $PYTHON_VERSION"
    exit 1
fi

echo "✅ Python $PYTHON_VERSION found"

# Check pip
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 not found. Install pip and try again."
    exit 1
fi

echo "✅ pip3 found"

# Optional virtual environment
read -p "🤔 Create a virtual environment? (y/n): " create_venv
if [ "$create_venv" = "y" ] || [ "$create_venv" = "Y" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    echo "✅ Virtual environment created and activated"
fi

# Install dependencies
echo "📦 Installing dependencies..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed successfully"
else
    echo "❌ Dependency installation failed"
    exit 1
fi

# Create directories
echo "📁 Creating directories..."
mkdir -p config data models docs examples scripts

# Default config
if [ ! -f "config/settings.json" ]; then
    echo "⚙️ Creating default configuration..."
    cat > config/settings.json << EOF
{
  "universal_detection": true,
  "occupancy_threshold": 0.6,
  "uncertainty_threshold": 0.3,
  "uncertainty_time_threshold": 3.0,
  "frequent_detection_threshold": 10,
  "frequent_detection_window": 10.0,
  "tracked_objects": [2, 67]
}
EOF
    echo "✅ Configuration file created"
fi

# Parking spaces file
if [ ! -f "data/parking_spaces.json" ]; then
    echo "🅿️ Creating parking spaces file..."
    echo "[]" > data/parking_spaces.json
    echo "✅ Parking spaces file created"
fi

# Optional CUDA check
if command -v nvidia-smi &> /dev/null; then
    echo "🎮 NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
    echo "✅ CUDA acceleration should be available"
    echo "💡 To force CPU, set force_cpu=true in config/settings.json"
else
    echo "⚠️ No NVIDIA GPU detected. The app will run on CPU"
    echo "💡 To force CPU, set force_cpu=true in config/settings.json"
fi

echo ""
echo "🎉 Setup finished successfully!"
echo ""
echo "📋 Next steps:"
echo "1. Set your video source in src/parking_detector.py"
echo "2. Run: cd src && python3 parking_detector.py"
echo "3. Click the four corners of each parking space"
echo "4. Press S to save"
echo ""
echo "📚 Documentation: docs/README_Detailed.md"
echo "🔧 Configuration: config/settings.json"
echo ""
echo "Happy detecting! 🚗"
