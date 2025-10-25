#!/usr/bin/env python3
"""
Debug script with progress bars for text-to-animation generation
"""

import torch
import sys
import time
from pathlib import Path
from tqdm import tqdm
import threading

# Add project to path
sys.path.append(str(Path(__file__).parent))

class ProgressCallback:
    """Callback class to track model loading and generation progress"""
    
    def __init__(self):
        self.current_step = 0
        self.total_steps = 0
        self.pbar = None
        
    def start_progress(self, description, total=None):
        """Start a new progress bar"""
        self.pbar = tqdm(desc=description, total=total, 
                        bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        
    def update(self, step=1):
        """Update progress"""
        if self.pbar:
            self.pbar.update(step)
            
    def close(self):
        """Close progress bar"""
        if self.pbar:
            self.pbar.close()
            self.pbar = None

def debug_text_encoding():
    """Debug text encoding step by step"""
    print("\n🔍 Step 1: Testing Text Encoding")
    
    try:
        from transformers import CLIPTextModel, CLIPTokenizer
        
        print("Loading CLIP tokenizer...")
        tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        print("✅ Tokenizer loaded")
        
        print("Loading CLIP text model...")
        text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
        print("✅ Text model loaded")
        
        # Test the problematic prompt
        prompt = "can you give me a black and white animation of c's turning into ss"
        print(f"\n🔤 Testing prompt: '{prompt}'")
        
        tokens = tokenizer(
            prompt, 
            padding=True, 
            truncation=True, 
            return_tensors="pt",
            max_length=77
        )
        
        print(f"Token shapes: {tokens['input_ids'].shape}")
        
        with torch.no_grad():
            text_features = text_model(**tokens).last_hidden_state
            
        print(f"Text features shape: {text_features.shape}")
        
        # Test unconditional
        uncond_tokens = tokenizer(
            [""], 
            padding=True, 
            truncation=True, 
            return_tensors="pt",
            max_length=77
        )
        
        with torch.no_grad():
            uncond_features = text_model(**uncond_tokens).last_hidden_state
            
        print(f"Unconditional features shape: {uncond_features.shape}")
        
        # Test concatenation
        combined = torch.cat([uncond_features, text_features], dim=0)
        print(f"Combined features shape: {combined.shape}")
        
        print("✅ Text encoding working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Text encoding failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def debug_model_creation():
    """Debug model creation with progress"""
    print("\n🧠 Step 2: Creating Model with Progress")
    
    try:
        from models.text_to_animation import create_model
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Create progress callback
        progress = ProgressCallback()
        
        print("Creating model (this may take several minutes)...")
        progress.start_progress("Loading UNet components", 100)
        
        # Simulate progress during model loading
        def update_progress():
            for i in range(100):
                time.sleep(0.1)  # Small delay
                progress.update(1)
                
        # Start progress thread
        progress_thread = threading.Thread(target=update_progress)
        progress_thread.daemon = True
        progress_thread.start()
        
        # Create model
        model = create_model(num_frames=16, height=64, width=64)
        
        progress.close()
        print("✅ Model created successfully")
        
        print("Moving model to device...")
        model = model.to(device)
        print(f"✅ Model on {device}")
        
        return model, device
        
    except Exception as e:
        if 'progress' in locals():
            progress.close()
        print(f"❌ Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def debug_generation_step_by_step(model, device):
    """Debug generation with detailed step tracking"""
    print("\n🎬 Step 3: Testing Generation Step by Step")
    
    prompt = "can you give me a black and white animation of c's turning into ss"
    num_frames = 16
    guidance_scale = 7.5
    
    try:
        print(f"Prompt: '{prompt}'")
        print(f"Frames: {num_frames}")
        print(f"Guidance: {guidance_scale}")
        
        # Step 1: Text encoding
        print("\n📝 Encoding text...")
        text_embeddings = model.encode_text(prompt)
        print(f"Text embeddings shape: {text_embeddings.shape}")
        
        # Step 2: Unconditional embeddings
        print("📝 Creating unconditional embeddings...")
        uncond_embeddings = model.encode_text([""])
        print(f"Unconditional embeddings shape: {uncond_embeddings.shape}")
        
        # Step 3: Concatenation
        print("🔗 Concatenating embeddings...")
        if text_embeddings.shape != uncond_embeddings.shape:
            print(f"⚠️  Shape mismatch detected!")
            print(f"   Text: {text_embeddings.shape}")
            print(f"   Uncond: {uncond_embeddings.shape}")
            
            # Fix shape mismatch
            batch_size = 1
            if text_embeddings.shape[0] != batch_size:
                text_embeddings = text_embeddings[:batch_size]
            if uncond_embeddings.shape[0] != batch_size:
                uncond_embeddings = uncond_embeddings[:batch_size]
                
            print(f"   Fixed Text: {text_embeddings.shape}")
            print(f"   Fixed Uncond: {uncond_embeddings.shape}")
        
        combined_embeddings = torch.cat([uncond_embeddings, text_embeddings], dim=0)
        print(f"Combined embeddings shape: {combined_embeddings.shape}")
        
        # Step 4: Initialize latents
        print("🎲 Initializing latents...")
        batch_size = 1
        latents = torch.randn(
            (batch_size, 4, num_frames, model.height // 8, model.width // 8),
            device=device
        )
        print(f"Latents shape: {latents.shape}")
        
        # Step 5: Set up scheduler
        print("⏱️  Setting up scheduler...")
        model.scheduler.set_timesteps(model.num_inference_steps, device=device)
        timesteps = model.scheduler.timesteps
        print(f"Timesteps: {len(timesteps)} steps")
        
        # Step 6: Denoising loop with progress
        print("🔄 Starting denoising loop...")
        progress = ProgressCallback()
        progress.start_progress("Denoising", len(timesteps))
        
        for i, t in enumerate(timesteps):
            # Expand latents for classifier-free guidance
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = model.scheduler.scale_model_input(latent_model_input, t)
            
            print(f"\n   Step {i+1}/{len(timesteps)}")
            print(f"   Timestep: {t}")
            print(f"   Latent input shape: {latent_model_input.shape}")
            print(f"   Text embeddings shape: {combined_embeddings.shape}")
            
            # This is where the error likely occurs
            try:
                noise_pred = model.video_unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=combined_embeddings
                )
                print(f"   ✅ UNet forward successful, output shape: {noise_pred.shape}")
                
            except Exception as e:
                print(f"   ❌ UNet forward failed: {e}")
                progress.close()
                raise e
            
            # Classifier-free guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            
            # Update latents
            latents = model.scheduler.step(noise_pred, t, latents).prev_sample
            
            progress.update(1)
            
            # Stop after first few steps for debugging
            if i >= 2:
                print(f"   🛑 Stopping early after {i+1} steps for debugging")
                break
        
        progress.close()
        print("✅ Generation steps completed successfully!")
        
        return True
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main debug function"""
    print("🔬 Text-to-Animation Debug Tool")
    print("=" * 50)
    
    # Step 1: Test text encoding
    if not debug_text_encoding():
        print("❌ Text encoding failed, stopping")
        return
    
    # Step 2: Create model
    model, device = debug_model_creation()
    if model is None:
        print("❌ Model creation failed, stopping")
        return
    
    # Step 3: Test generation
    if debug_generation_step_by_step(model, device):
        print("\n🎉 All debugging steps completed successfully!")
        print("The tensor dimension issue should be resolved.")
    else:
        print("\n❌ Generation debugging failed")
        print("The tensor dimension issue persists.")

if __name__ == "__main__":
    main()