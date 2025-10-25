# Text-to-Animation Model

A deep learning model that generates black and white animations from text descriptions.

## Features

- Text-to-video generation using diffusion models
- **GPU acceleration** with CUDA support
- Black and white animation output
- Configurable animation length and quality
- Pre-trained model support
- Custom training pipeline

## Installation

### Using Poetry (Recommended - GPU Support)

```bash
# Install Poetry if you haven't already
curl -sSL https://install.python-poetry.org | python3 -

# Install with GPU support
poetry install

# Or use the setup script
python3 poetry_setup.py
```

### Using Make (Easiest)

```bash
# Complete setup with GPU support
make setup

# Check GPU availability
make gpu-check

# Quick demo
make demo
```

### Using pip (Fallback)

```bash
pip install -r requirements.txt
```

## Quick Start

### GUI Application (Easiest!)

Launch the graphical user interface for easy text-to-animation generation:

```bash
# Launch GUI with Poetry
make gui

# Or directly
poetry run python run_gui.py

# Or using the shell script
./launch_gui.sh
```

**GUI Features:**
- 🎬 Real-time text-to-animation generation
- 🎮 Interactive parameter controls (frames, guidance scale)
- 📺 Built-in animation player with play/pause
- 💾 One-click GIF export
- 🖥️ GPU acceleration with status display
- 🎨 Dark theme interface

### With Poetry (GPU)

```bash
# Quick setup and demo
python3 quick_start.py all

# Or run individual commands
poetry run python examples/generate_animation.py --prompt "A cat walking in the rain" --device cuda
```

### Python API

```python
from models.text_to_animation import create_model
import torch

# Create model with GPU support
device = "cuda" if torch.cuda.is_available() else "cpu"
model = create_model(num_frames=16, height=64, width=64)
model = model.to(device)

# Generate animation from text
animation = model.generate("A cat walking in the rain")

# Save animation
model.save_animation(animation, "output.gif")
```

## Project Structure

- `models/` - Core model implementations
- `training/` - Training scripts and utilities
- `utils/` - Helper functions and data processing
- `examples/` - Example scripts and notebooks
- `configs/` - Configuration files

## Usage

See `examples/generate_animation.py` for detailed usage examples.