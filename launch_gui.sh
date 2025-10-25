#!/bin/bash
# Animation GUI Launcher Script

echo "🎬 Text-to-Animation GUI Launcher"
echo "================================="

# Check if Poetry is available
if command -v poetry &> /dev/null; then
    echo "📦 Using Poetry environment..."
    poetry run python run_gui.py
else
    echo "🐍 Using system Python..."
    python3 run_gui.py
fi