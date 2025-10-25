#!/usr/bin/env python3
"""
Debug script to test the specific prompt and save output
"""
import torch
import numpy as np
from pathlib import Path
import traceback
from PIL import Image
import os
import time
from tqdm import tqdm

def create_gif_from_frames(frames, output_path, duration=200):
    """Create GIF from numpy frames"""
    try:
        print(f"Creating GIF with {len(frames)} frames...")
        print(f"Frame shape: {frames[0].shape}")
        
        # Convert frames to PIL Images
        pil_frames = []
        
        with tqdm(total=len(frames), desc="Converting frames") as pbar:
            for i, frame in enumerate(frames):
                pbar.set_description(f"Processing frame {i}")
                
                # Ensure frame is in correct format
                if frame.dtype != np.uint8:
                    # Normalize to 0-255 range
                    if frame.min() < 0 or frame.max() > 1:
                        frame = np.clip((frame + 1) / 2, 0, 1)  # From [-1,1] to [0,1]
                    frame = (frame * 255).astype(np.uint8)
                
                # Handle different shapes
                if len(frame.shape) == 4:  # (1, C, H, W)
                    frame = frame[0]  # Remove batch dimension
                if len(frame.shape) == 3:  # (C, H, W)
                    if frame.shape[0] == 1:  # Grayscale
                        frame = frame[0]  # (H, W)
                    elif frame.shape[0] == 3:  # RGB
                        frame = frame.transpose(1, 2, 0)  # (H, W, C)
                
                # Convert to PIL
                if len(frame.shape) == 2:  # Grayscale
                    pil_frame = Image.fromarray(frame, mode='L')
                else:  # RGB
                    pil_frame = Image.fromarray(frame, mode='RGB')
                    
                pil_frames.append(pil_frame)
                pbar.update(1)
        
        # Save as GIF
        if pil_frames:
            print("💾 Saving GIF file...")
            pil_frames[0].save(
                output_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=duration,
                loop=0
            )
            print(f"✅ GIF saved successfully: {output_path}")
            return True
        else:
            print("❌ No frames to save")
            return False
            
    except Exception as e:
        print(f"❌ Error creating GIF: {e}")
        traceback.print_exc()
        return False

def main():
    print("🔍 Testing specific prompt: 'can you give me a generated clip of cs turning into ss'")
    print("="*80)
    
    overall_start_time = time.time()
    
    try:
        # Import our model
        print("📦 Importing model components...")
        with tqdm(total=4, desc="Loading") as pbar:
            pbar.set_description("Importing core modules")
            from models.text_to_animation import create_model
            pbar.update(1)
            
            pbar.set_description("Checking device")
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"\n🔧 Using device: {device}")
            pbar.update(1)
            
            pbar.set_description("Creating model")
            print("🏗️ Creating model (this may take 30-60 seconds)...")
            start_time = time.time()
            model = create_model(
                num_frames=8,
                height=64,
                width=64
            )
            pbar.update(1)
            
            pbar.set_description("Moving to device")
            model = model.to(device)
            creation_time = time.time() - start_time
            print(f"✅ Model created and moved to {device} in {creation_time:.1f}s")
            pbar.update(1)
        
        # Test prompt
        prompt = "can you give me a generated clip of cs turning into ss"
        print(f"📝 Testing prompt: '{prompt}'")
        
        # Generate with detailed debugging
        print("🎬 Starting generation...")
        try:
            with torch.no_grad():
                # Test text encoding first
                print("🔤 Testing text encoding...")
                start_time = time.time()
                
                text_encoder = model.text_encoder
                
                with tqdm(total=6, desc="Text Processing") as pbar:
                    pbar.set_description("Tokenizing prompt")
                    prompt_tokens = text_encoder.tokenizer(
                        prompt,
                        padding="max_length",
                        max_length=77,
                        truncation=True,
                        return_tensors="pt"
                    ).input_ids.to(device)
                    pbar.update(1)
                    
                    pbar.set_description("Tokenizing unconditional")
                    uncond_tokens = text_encoder.tokenizer(
                        "",
                        padding="max_length", 
                        max_length=77,
                        truncation=True,
                        return_tensors="pt"
                    ).input_ids.to(device)
                    pbar.update(1)
                    
                    print(f"\nPrompt tokens shape: {prompt_tokens.shape}")
                    print(f"Uncond tokens shape: {uncond_tokens.shape}")
                    
                    pbar.set_description("Combining tokens")
                    all_tokens = torch.cat([uncond_tokens, prompt_tokens], dim=0)
                    print(f"Combined tokens shape: {all_tokens.shape}")
                    pbar.update(1)
                    
                    pbar.set_description("Encoding text (slow step)")
                    encoding_start = time.time()
                    all_embeddings = text_encoder.text_model(all_tokens).last_hidden_state
                    encoding_time = time.time() - encoding_start
                    print(f"All embeddings shape: {all_embeddings.shape} (took {encoding_time:.1f}s)")
                    pbar.update(1)
                    
                    pbar.set_description("Splitting embeddings")
                    uncond_embeddings, text_embeddings = all_embeddings.chunk(2)
                    print(f"Split - Uncond: {uncond_embeddings.shape}, Text: {text_embeddings.shape}")
                    pbar.update(1)
                    
                    text_time = time.time() - start_time
                    pbar.set_description(f"Text processing complete ({text_time:.1f}s)")
                    pbar.update(1)
                
                # Now test the full generation
                print("🎯 Running full generation (this is the slow part)...")
                gen_start = time.time()
                
                result = model.generate(
                    prompt=prompt,
                    guidance_scale=7.5,
                    num_frames=8
                )
                
                gen_time = time.time() - gen_start
                
                print(f"✅ Generation successful in {gen_time:.1f}s!")
                print(f"Result type: {type(result)}")
                print(f"Result shape: {result.shape}")
                print(f"Result dtype: {result.dtype}")
                print(f"Result range: [{result.min():.3f}, {result.max():.3f}]")
                
                # Convert to numpy for saving
                print("💾 Converting and saving results...")
                save_start = time.time()
                
                if isinstance(result, torch.Tensor):
                    result_np = result.cpu().numpy()
                else:
                    result_np = result
                
                print(f"Numpy shape: {result_np.shape}")
                
                # Expected shape: (num_frames, channels, height, width) or (batch, num_frames, channels, height, width)
                if len(result_np.shape) == 5:  # (batch, frames, channels, height, width)
                    result_np = result_np[0]  # Remove batch dimension
                
                if len(result_np.shape) == 4:  # (frames, channels, height, width)
                    frames = []
                    
                    with tqdm(total=result_np.shape[0], desc="Processing frames") as pbar:
                        for i in range(result_np.shape[0]):
                            frame = result_np[i]  # (channels, height, width)
                            frames.append(frame)
                            pbar.update(1)
                    
                    print(f"Extracted {len(frames)} frames")
                    
                    # Save as GIF
                    output_path = "test_cs_to_ss_animation.gif"
                    print("🎨 Creating GIF...")
                    success = create_gif_from_frames(frames, output_path)
                    
                    save_time = time.time() - save_start
                    
                    if success:
                        total_time = time.time() - overall_start_time
                        print(f"🎉 Animation saved successfully: {output_path}")
                        print(f"📁 Full path: {os.path.abspath(output_path)}")
                        
                        # Check if we need to upscale
                        target_width, target_height = 384, 384  # Use CLI args if available
                        from PIL import Image
                        test_gif = Image.open(output_path)
                        actual_w, actual_h = test_gif.size
                        print(f"Generated GIF size: {actual_w}x{actual_h}")
                        
                        if actual_w < target_width or actual_h < target_height:
                            print(f"🔧 Upscaling from {actual_w}x{actual_h} to {target_width}x{target_height}...")
                            
                            # Extract and upscale frames
                            upscale_frames = []
                            durations = []
                            try:
                                while True:
                                    duration = test_gif.info.get('duration', 125)
                                    durations.append(duration)
                                    frame = test_gif.convert('RGB')
                                    upscaled_frame = frame.resize((target_width, target_height), Image.LANCZOS)
                                    upscale_frames.append(upscaled_frame)
                                    test_gif.seek(test_gif.tell() + 1)
                            except EOFError:
                                pass
                            
                            # Save upscaled version
                            upscaled_path = output_path.replace('.gif', '_upscaled.gif')
                            if upscale_frames:
                                upscale_frames[0].save(upscaled_path, save_all=True, append_images=upscale_frames[1:], 
                                                     duration=durations[0] if durations else 125, loop=0)
                                print(f"✅ Upscaled GIF saved to {upscaled_path}")
                                
                                # Show file sizes
                                original_size = os.path.getsize(output_path)
                                upscaled_size = os.path.getsize(upscaled_path) 
                                print(f"📊 File sizes: {original_size} bytes → {upscaled_size} bytes")
                            else:
                                print("⚠️ Could not extract frames for upscaling")
                        else:
                            print(f"✅ GIF already at target size: {actual_w}x{actual_h}")
                        
                        print(f"⏱️  Total time: {total_time:.1f}s (save: {save_time:.1f}s)")
                    else:
                        print("❌ Failed to save animation")
                        
                        # Try saving individual frames as PNG for debugging
                        print("💾 Saving individual frames for debugging...")
                        os.makedirs("debug_frames", exist_ok=True)
                        
                        with tqdm(total=len(frames), desc="Saving debug frames") as pbar:
                            for i, frame in enumerate(frames):
                                try:
                                    # Normalize frame
                                    if frame.dtype != np.uint8:
                                        if frame.min() < 0 or frame.max() > 1:
                                            frame_norm = np.clip((frame + 1) / 2, 0, 1)
                                        else:
                                            frame_norm = frame
                                        frame_norm = (frame_norm * 255).astype(np.uint8)
                                    else:
                                        frame_norm = frame
                                    
                                    if len(frame_norm.shape) == 3 and frame_norm.shape[0] == 1:
                                        frame_norm = frame_norm[0]  # Remove channel dimension for grayscale
                                    
                                    if len(frame_norm.shape) == 3 and frame_norm.shape[0] == 3:
                                        frame_norm = frame_norm.transpose(1, 2, 0)  # CHW to HWC
                                    
                                    img = Image.fromarray(frame_norm, mode='L' if len(frame_norm.shape) == 2 else 'RGB')
                                    img.save(f"debug_frames/frame_{i:03d}.png")
                                    pbar.set_description(f"Saved frame {i:03d}")
                                    pbar.update(1)
                                except Exception as e:
                                    print(f"Failed to save frame {i}: {e}")
                                    pbar.update(1)
                
                else:
                    print(f"❌ Unexpected result shape: {result_np.shape}")
                    print("Expected: (frames, channels, height, width)")
                
        except Exception as gen_error:
            print(f"❌ Generation error: {gen_error}")
            traceback.print_exc()
            
            # Try to identify the specific issue
            print("\n🔍 Debugging the error...")
            
            # Check if it's a tensor type issue
            if "cannot handle this type" in str(gen_error):
                print("This appears to be a tensor type/dtype issue")
                print("Checking model components...")
                
                # Check text encoder
                try:
                    text_emb = model.text_encoder("test")
                    print(f"Text encoder output type: {type(text_emb)}, shape: {text_emb.shape}")
                except Exception as e:
                    print(f"Text encoder error: {e}")
                
                # Check UNet
                try:
                    dummy_latent = torch.randn(1, 4, 8, 8, device=device)
                    dummy_timestep = torch.tensor([500], device=device)
                    dummy_encoder_hidden_states = torch.randn(1, 77, 768, device=device)
                    
                    unet_out = model.unet(dummy_latent, dummy_timestep, dummy_encoder_hidden_states)
                    print(f"UNet output type: {type(unet_out)}")
                    if hasattr(unet_out, 'sample'):
                        print(f"UNet sample shape: {unet_out.sample.shape}")
                    else:
                        print(f"UNet output shape: {unet_out.shape}")
                except Exception as e:
                    print(f"UNet error: {e}")
                    traceback.print_exc()
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure you're running this from the Animation directory")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()