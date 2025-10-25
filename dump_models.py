#!/usr/bin/env python3
"""
Script to dump text representations of all models used in the text-to-animation pipeline
"""
import torch
import os
from models.text_to_animation import create_model
import io
import sys

def capture_model_structure(model, name):
    """Capture the string representation of a model"""
    # Capture print output
    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()
    
    try:
        print(f"=" * 80)
        print(f"MODEL: {name}")
        print(f"=" * 80)
        print(f"Type: {type(model)}")
        print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        print(f"Device: {next(model.parameters()).device}")
        print()
        
        print("ARCHITECTURE:")
        print("-" * 40)
        print(model)
        print()
        
        print("NAMED MODULES:")
        print("-" * 40)
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # Only leaf modules
                params = sum(p.numel() for p in module.parameters())
                print(f"{name}: {type(module).__name__} ({params:,} parameters)")
        print()
        
        print("PARAMETER SUMMARY:")
        print("-" * 40)
        total_params = 0
        trainable_params = 0
        for name, param in model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
            print(f"{name}: {param.shape} ({param.numel():,} params, {'trainable' if param.requires_grad else 'frozen'})")
        
        print()
        print(f"TOTAL PARAMETERS: {total_params:,}")
        print(f"TRAINABLE PARAMETERS: {trainable_params:,}")
        print(f"FROZEN PARAMETERS: {total_params - trainable_params:,}")
        
    finally:
        sys.stdout = old_stdout
    
    return captured_output.getvalue()

def main():
    print("🔍 Creating model representations...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Create output directory
    os.makedirs("model_representation", exist_ok=True)
    
    try:
        # Create the full model
        print("📦 Loading complete text-to-animation model...")
        model = create_model(num_frames=8, height=128, width=128)
        model = model.to(device)
        
        # Dump complete model
        print("💾 Dumping complete model structure...")
        complete_model_text = capture_model_structure(model, "Complete Text-to-Animation Model")
        with open("model_representation/complete_model.txt", "w") as f:
            f.write(complete_model_text)
        
        # Dump individual components
        print("💾 Dumping individual components...")
        
        # Text Encoder
        text_encoder_text = capture_model_structure(model.text_encoder, "Text Encoder (CLIP)")
        with open("model_representation/text_encoder.txt", "w") as f:
            f.write(text_encoder_text)
        
        # Video UNet
        video_unet_text = capture_model_structure(model.video_unet, "Video UNet")
        with open("model_representation/video_unet.txt", "w") as f:
            f.write(video_unet_text)
        
        # VAE Decoder
        vae_text = capture_model_structure(model.vae, "VAE Decoder")
        with open("model_representation/vae_decoder.txt", "w") as f:
            f.write(vae_text)
        
        # Scheduler info
        scheduler_info = f"""
{"=" * 80}
MODEL: DDIM Scheduler
{"=" * 80}
Type: {type(model.scheduler)}
Configuration: {model.scheduler.config}

Scheduler State:
- num_train_timesteps: {model.scheduler.config.num_train_timesteps}
- beta_start: {model.scheduler.config.beta_start}
- beta_end: {model.scheduler.config.beta_end}
- beta_schedule: {model.scheduler.config.beta_schedule}
- trained_betas: {model.scheduler.config.trained_betas}
- clip_sample: {model.scheduler.config.clip_sample}
- set_alpha_to_one: {model.scheduler.config.set_alpha_to_one}
- skip_prk_steps: {model.scheduler.config.skip_prk_steps}
- steps_offset: {model.scheduler.config.steps_offset}
- prediction_type: {model.scheduler.config.prediction_type}
- thresholding: {model.scheduler.config.thresholding}
- dynamic_thresholding_ratio: {model.scheduler.config.dynamic_thresholding_ratio}
- sample_max_value: {model.scheduler.config.sample_max_value}
- timestep_spacing: {model.scheduler.config.timestep_spacing}
- rescale_betas_zero_snr: {model.scheduler.config.rescale_betas_zero_snr}

Methods:
{[method for method in dir(model.scheduler) if not method.startswith('_')]}
"""
        
        with open("model_representation/scheduler.txt", "w") as f:
            f.write(scheduler_info)
        
        # Model summary
        summary = f"""
TEXT-TO-ANIMATION MODEL SUMMARY
{"=" * 50}

Generated on: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}
PyTorch Version: {torch.__version__}
CUDA Available: {torch.cuda.is_available()}

PIPELINE COMPONENTS:
1. Text Encoder: CLIP from runwayml/stable-diffusion-v1-5
2. Video UNet: Custom 3D UNet with temporal attention
3. VAE Decoder: AutoencoderKL from runwayml/stable-diffusion-v1-5
4. Scheduler: DDIM Scheduler

GENERATION FLOW:
Text → CLIP Embeddings → UNet Denoising → VAE Decode → Video Frames

MEMORY USAGE:
- Text Encoder: ~{sum(p.numel() for p in model.text_encoder.parameters()) // 1000000}M parameters
- Video UNet: ~{sum(p.numel() for p in model.video_unet.parameters()) // 1000000}M parameters  
- VAE Decoder: ~{sum(p.numel() for p in model.vae.parameters()) // 1000000}M parameters

TOTAL MODEL SIZE: ~{sum(p.numel() for p in model.parameters()) // 1000000}M parameters

FILES GENERATED:
- complete_model.txt: Full model architecture
- text_encoder.txt: CLIP text encoder details
- video_unet.txt: 3D UNet architecture
- vae_decoder.txt: VAE decoder structure  
- scheduler.txt: DDIM scheduler configuration
- model_summary.txt: This overview file
"""
        
        with open("model_representation/model_summary.txt", "w") as f:
            f.write(summary)
        
        print("✅ Model representations saved!")
        print("\nGenerated files:")
        for file in os.listdir("model_representation"):
            size = os.path.getsize(f"model_representation/{file}")
            print(f"  - {file} ({size:,} bytes)")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()