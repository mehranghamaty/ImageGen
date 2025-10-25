# Troubleshooting Guide

## Common Issues and Solutions

### 1. "Sizes of tensors must match except in dimension 0"

**Problem**: Tensor dimension mismatch in the model
**Solution**: ✅ **FIXED** - Updated the text encoding and model configuration.

**Root Causes Fixed**:
1. **Inconsistent sequence length**: Prompt and empty string had different token lengths (17 vs 2)
2. **Wrong CLIP model**: Used CLIP-ViT-Base (512D) instead of CLIP-ViT-Large (768D)

**Technical Details of the fix**:
- Modified text encoding to process conditional and unconditional text together
- Ensures consistent padding and sequence length across all embeddings
- Changed to correct CLIP model (`runwayml/stable-diffusion-v1-5` text encoder)
- Fixed VideoUNet forward method for proper tensor handling

### 2. GUI Won't Start

**Symptoms**: 
- "No module named 'tkinter'"
- GUI window doesn't appear

**Solutions**:
```bash
# Install tkinter
sudo apt install python3-tk

# Test if tkinter works
poetry run python -c "import tkinter; print('OK')"
```

### 3. Model Loading Fails

**Symptoms**:
- "CUDA out of memory"
- "Model loading failed"

**Solutions**:
```bash
# Check GPU memory
nvidia-smi

# Use smaller model parameters
# In the GUI, the model automatically uses smaller dimensions (64x64)

# Check available disk space (models are ~3.5GB)
df -h

# Clear PyTorch cache if needed
poetry run python -c "import torch; torch.cuda.empty_cache()"
```

### 4. Generation is Very Slow

**Possible causes**:
- Running on CPU instead of GPU
- Too many frames requested
- Other GPU processes running

**Solutions**:
```bash
# Check if CUDA is being used
make gpu-check

# Start with fewer frames (4-8)
# Use guidance scale 7.5
# Close other GPU applications
```

### 5. Generated Animations Look Poor

**Tuning tips**:
- **For sharper details**: Increase guidance scale (10-15)
- **For more creativity**: Decrease guidance scale (5-7)
- **For longer animations**: Increase frames (16-24)
- **For faster testing**: Use fewer frames (4-8)

### 6. Can't Save GIF Files

**Symptoms**:
- "Save failed" error
- Permission denied

**Solutions**:
```bash
# Check write permissions in current directory
ls -la

# Try saving to a different location
# Use the file dialog to choose a writable directory

# Check disk space
df -h
```

### 7. Memory Issues

**Symptoms**:
- "CUDA out of memory"
- System becomes unresponsive

**Solutions**:
```bash
# Reduce frame count to 4-8
# Close other applications
# Use CPU mode if necessary

# Check memory usage
nvidia-smi  # For GPU
free -h     # For system RAM
```

### 8. Installation Issues

**Symptoms**:
- Poetry install fails
- Missing dependencies

**Solutions**:
```bash
# Update Poetry
curl -sSL https://install.python-poetry.org | python3 -

# Clear Poetry cache
poetry cache clear pypi --all

# Reinstall dependencies
rm poetry.lock
poetry install

# Install tkinter separately
sudo apt install python3-tk
```

## Testing Your Installation

Run this comprehensive test:

```bash
# Test all components
python3 demo_gui.py

# Or test manually
make gpu-check          # Check GPU status
poetry install          # Install dependencies  
make gui                # Launch GUI
```

## Performance Optimization

### For Better Speed:
1. Use GPU (CUDA) - 10-20x faster than CPU
2. Start with 8 frames, increase gradually
3. Use guidance scale 7.5 for balanced results
4. Close other GPU applications

### For Better Quality:
1. Use more frames (16-24)
2. Higher guidance scale (10-15)
3. Clear, descriptive prompts
4. Focus on movement and action

## Getting Help

If you're still having issues:

1. **Check the terminal output** - The GUI shows detailed error messages
2. **Test basic functionality** - Run `python3 demo_gui.py`
3. **Verify GPU setup** - Run `make gpu-check`
4. **Check model loading** - Look for download progress in terminal

## Recent Fixes Applied

✅ **Tensor Dimension Mismatch** (October 2025)
- Fixed VideoUNet forward method
- Improved text embedding handling
- Corrected frame expansion logic
- Fixed final convolution layer

✅ **CUDA Support** 
- Automatic GPU detection
- Proper device handling
- Memory optimization

✅ **GUI Stability**
- Better error handling
- Progress indicators
- Memory management