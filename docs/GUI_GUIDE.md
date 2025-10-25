# Text-to-Animation GUI Guide

## Getting Started

### Launch the GUI

There are several ways to start the GUI:

```bash
# Method 1: Using Makefile (recommended)
make gui

# Method 2: Direct Poetry command
poetry run python run_gui.py

# Method 3: Using launch script
./launch_gui.sh

# Method 4: Test first, then launch
python3 demo_gui.py
```

## GUI Interface

### Main Components

1. **Title Bar**: Shows application name and current device (GPU/CPU)
2. **Prompt Input**: Text area where you type your animation description
3. **Parameters**: Controls for frames and guidance scale
4. **Control Buttons**: Generate, Save, and Play/Pause buttons
5. **Animation Display**: Shows generated animations
6. **Status Bar**: Progress and status information

### Controls

#### Prompt Input
- Type descriptive text about what you want to animate
- Keep it simple and focus on movement
- Examples: "A cat walking", "Clouds moving", "Fire flickering"

#### Parameters
- **Frames**: Number of animation frames (4-32)
  - More frames = longer animation but slower generation
  - Start with 8-16 for testing
  
- **Guidance Scale**: How closely to follow the prompt (1.0-15.0)
  - 7.5: Balanced (recommended)
  - Higher values: More detailed but potentially over-processed
  - Lower values: More creative but less accurate

#### Buttons
- **🎬 Generate Animation**: Creates the animation from your prompt
- **💾 Save as GIF**: Exports current animation as a GIF file
- **▶️ Play / ⏸️ Pause**: Controls animation playback

## Tips for Best Results

### Prompt Writing
✅ **Good prompts:**
- "A butterfly flying through flowers"
- "Waves crashing on rocks"
- "Smoke rising from a fire"
- "A bird soaring through clouds"

❌ **Avoid:**
- Very complex scenes with many objects
- Static descriptions without movement
- Overly long or complicated sentences

### Performance Settings
- **For quick testing**: 8 frames, guidance 7.5
- **For quality**: 16 frames, guidance 10.0
- **For experimentation**: 4 frames, guidance 5.0-15.0

### Hardware Considerations
- **GPU (CUDA)**: Fast generation, can handle larger animations
- **CPU**: Slower but still functional, use fewer frames

## Workflow

1. **Start the GUI**
   ```bash
   make gui
   ```

2. **Wait for model to load** (shows in status bar)

3. **Enter your prompt**
   - Type in the text area
   - Be descriptive about movement

4. **Adjust parameters** (optional)
   - Set number of frames
   - Adjust guidance scale

5. **Generate animation**
   - Click "Generate Animation"
   - Wait for completion (progress bar shows status)

6. **Review and save**
   - Animation plays automatically
   - Use Play/Pause to control playback
   - Click "Save as GIF" to export

## Troubleshooting

### GUI Won't Start
```bash
# Check if tkinter is installed
sudo apt install python3-tk

# Test dependencies
poetry run python -c "import tkinter; print('OK')"
```

### Model Loading Issues
- Ensure GPU drivers are installed for CUDA support
- Check available disk space (models are large)
- Verify Poetry environment is set up correctly

### Generation Errors
- Try simpler prompts
- Reduce number of frames
- Check available GPU memory
- Restart the GUI if needed

### Performance Issues
- Use fewer frames for faster generation
- Close other GPU-intensive applications
- Monitor GPU memory usage

## Keyboard Shortcuts

- **Ctrl+C**: Copy text from prompt
- **Ctrl+V**: Paste text to prompt
- **Enter**: Generate animation (when in prompt area)
- **Space**: Play/Pause animation (when focused on controls)

## File Management

### Saved Animations
- Default location: Current directory
- Format: GIF with 10 FPS
- Naming: Choose your own filename
- Size: Depends on frame count and resolution

### Temporary Files
- The GUI doesn't create temporary files
- Animations are generated in memory
- Only saved when you explicitly export

## Advanced Usage

### Batch Generation
For multiple animations, you can:
1. Generate one animation
2. Save it
3. Change prompt
4. Generate next animation
5. Repeat

### Integration
The GUI uses the same model as the command-line tools, so you can:
- Use GUI for experimentation
- Use command-line for batch processing
- Use training scripts for custom models

## Getting Help

If you encounter issues:
1. Check the terminal output for error messages
2. Verify your Poetry environment is active
3. Test model loading with `demo_gui.py`
4. Check GPU status with `make gpu-check`

For more advanced usage, see the main README.md and command-line examples.