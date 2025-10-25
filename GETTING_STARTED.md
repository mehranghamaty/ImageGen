# Getting Started with Text-to-Animation Model

This guide will help you get started with the text-to-animation deep learning model.

## Quick Start (Recommended)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the quick start script:**
   ```bash
   python quick_start.py all
   ```

This will install dependencies, create sample data, and run a demo.

## Manual Setup

### 1. Install Dependencies

```bash
pip install torch torchvision transformers diffusers accelerate datasets pillow opencv-python numpy matplotlib tqdm einops imageio imageio-ffmpeg
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### 2. Test Installation

```bash
python test_model.py
```

This will run tests to verify everything is working correctly.

### 3. Generate Your First Animation

```bash
python examples/generate_animation.py --prompt "A cat walking in the rain" --output my_animation.gif
```

## Usage Examples

### Basic Animation Generation

```python
from models.text_to_animation import create_model
import torch

# Create model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = create_model(num_frames=16, height=64, width=64)
model = model.to(device)
model.eval()

# Generate animation
animation = model.generate("A bird flying gracefully")

# Save animation
model.save_animation(animation, "bird_animation.gif", fps=8)
```

### Command Line Usage

Generate a single animation:
```bash
python examples/generate_animation.py \
    --prompt "Rain falling gently" \
    --output rain.gif \
    --num_frames 20 \
    --fps 10
```

Generate multiple animations:
```bash
python examples/generate_animation.py --demo
```

### Training Your Own Model

1. **Prepare your dataset:**
   Create a directory with videos and an `annotations.json` file:
   ```json
   [
     {"video_file": "video1.mp4", "text": "A cat walking"},
     {"video_file": "video2.mp4", "text": "Rain falling"}
   ]
   ```

2. **Train the model:**
   ```bash
   python examples/train_model.py \
       --data_dir /path/to/your/data \
       --annotations /path/to/annotations.json \
       --epochs 100 \
       --batch_size 4
   ```

### Jupyter Notebook Demo

For an interactive experience, open the Jupyter notebook:
```bash
jupyter notebook examples/text_to_animation_demo.ipynb
```

## Project Structure

```
Animation/
├── models/                 # Core model implementations
│   ├── text_to_animation.py   # Main model
│   └── __init__.py
├── training/              # Training scripts
│   ├── trainer.py            # Training logic
│   └── __init__.py
├── utils/                 # Utility functions
│   ├── video_utils.py        # Video processing
│   └── __init__.py
├── examples/              # Example scripts
│   ├── generate_animation.py  # Generation script
│   ├── train_model.py        # Training script
│   └── text_to_animation_demo.ipynb
├── configs/               # Configuration files
│   ├── default.yaml          # Default config
│   └── quick_test.yaml       # Quick test config
├── requirements.txt       # Dependencies
├── README.md             # Main documentation
├── quick_start.py        # Quick start script
└── test_model.py         # Test suite
```

## Model Configuration

You can customize the model behavior by modifying parameters:

```python
model = create_model(
    num_frames=16,        # Number of frames in animation
    height=64,           # Animation height
    width=64,            # Animation width
    num_inference_steps=50  # Denoising steps (quality vs speed)
)
```

## Advanced Features

### Custom Training

```python
from training.trainer import VideoTrainer, VideoDataset

# Create dataset
dataset = VideoDataset(
    data_dir="your_data",
    annotations_file="annotations.json",
    num_frames=16,
    height=64,
    width=64
)

# Create trainer
trainer = VideoTrainer(
    model=model,
    train_dataset=dataset,
    batch_size=2,
    learning_rate=1e-4,
    num_epochs=100
)

# Train
trainer.train()
```

### Video Processing Utilities

```python
from utils.video_utils import video_to_frames, frames_to_gif

# Convert video to frames
frames = video_to_frames("input.mp4", max_frames=16)

# Save frames as GIF
frames_to_gif(frames, "output.gif", fps=8)
```

## Performance Tips

1. **GPU Usage:** The model runs much faster on GPU. Use `device="cuda"` if available.

2. **Memory Management:** For large animations, reduce batch size or use gradient checkpointing.

3. **Quality vs Speed:** 
   - Increase `num_inference_steps` for better quality
   - Decrease for faster generation

4. **Resolution:** Start with 64x64 for testing, increase for production.

## Troubleshooting

### Common Issues

1. **Import Errors:**
   ```bash
   pip install -r requirements.txt
   ```

2. **CUDA Out of Memory:**
   - Reduce batch size
   - Use smaller model dimensions
   - Use CPU: `device="cpu"`

3. **Slow Generation:**
   - Use GPU if available
   - Reduce `num_inference_steps`
   - Use smaller model dimensions

### Getting Help

1. Run the test suite: `python test_model.py`
2. Check the examples in `examples/` directory
3. Review the Jupyter notebook for detailed explanations

## Next Steps

1. **Experiment** with different prompts and parameters
2. **Train** on your own video dataset
3. **Extend** the model for specific use cases
4. **Optimize** for your hardware setup

## Model Architecture

The model consists of:
- **Text Encoder**: CLIP-based text understanding
- **Video UNet**: 3D convolutional network with temporal attention
- **Diffusion Scheduler**: DDIM scheduler for denoising
- **Output Processing**: Conversion to black and white animations

For more details, see the code documentation and examples.