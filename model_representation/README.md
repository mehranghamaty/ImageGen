# Model Representations

This folder contains detailed text dumps of all neural network models used in the text-to-animation generation pipeline.

## 📊 **Model Overview**
- **Total Parameters**: ~1.08 billion parameters
- **GPU Memory**: Approximately 4-6GB VRAM required
- **Architecture**: Diffusion-based video generation with temporal attention

## 📁 **Files Description**

### `model_summary.txt` (926 bytes)
**Quick overview and statistics**
- Pipeline components summary
- Memory usage breakdown  
- Parameter counts
- Generation flow diagram

### `complete_model.txt` (237KB) 
**Full model architecture dump**
- Complete model tree structure
- All layers and modules
- Parameter shapes and counts
- Trainable vs frozen parameters

### `text_encoder.txt` (32KB)
**CLIP Text Encoder Details**
- Based on: `runwayml/stable-diffusion-v1-5`
- Parameters: ~123M
- Converts text prompts to 768-dimensional embeddings
- Includes tokenizer and transformer layers

### `video_unet.txt` (142KB) ⭐ **LARGEST COMPONENT**
**Custom 3D UNet Architecture** 
- Parameters: ~874M (80% of total model)
- Custom temporal attention layers
- Based on Stable Diffusion UNet2DConditionModel
- Processes latent space denoising over time

### `vae_decoder.txt` (43KB)
**VAE Decoder Architecture**
- Based on: `runwayml/stable-diffusion-v1-5` 
- Parameters: ~83M
- Converts latent space (4 channels) to RGB images (3 channels)
- Includes encoder and decoder networks

### `scheduler.txt` (2KB)
**DDIM Scheduler Configuration**
- Denoising scheduler parameters
- Timestep configuration
- Beta schedules for noise removal

## 🔍 **How to Read the Files**

### Parameter Format:
```
layer_name: LayerType (X,XXX parameters, trainable/frozen)
tensor_name: torch.Size([dimensions]) (X,XXX params, trainable/frozen)
```

### Architecture Format:
```
ModelName(
  (submodule1): SubModule(...)
  (submodule2): SubModule(...)
)
```

## 🧠 **Key Architectural Insights**

1. **Text Processing**: CLIP encoder converts text → 768D embeddings
2. **Denoising Core**: UNet processes noisy latents → clean latents  
3. **Temporal**: Custom attention layers handle frame-to-frame relationships
4. **Image Generation**: VAE decoder converts latents → 512x512 RGB images
5. **Black & White**: RGB→Grayscale conversion using luminance weights

## 💡 **Memory Optimization Notes**

- VAE processes frames individually to reduce memory usage
- Gradient computation disabled during inference (`torch.no_grad()`)
- CUDA cache cleared between frame processing
- Fallback to simple decoding if VAE runs out of memory

## 🔧 **Model Loading**

The models are loaded from Hugging Face:
```python
# Text encoder from Stable Diffusion
CLIPTextModel.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="text_encoder")

# UNet from Stable Diffusion (adapted for video)
UNet2DConditionModel.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="unet")

# VAE from Stable Diffusion
AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae")
```

---
*Generated on October 22, 2025*  
*Total file size: ~456KB of model documentation*