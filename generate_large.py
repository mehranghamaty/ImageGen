#!/usr/bin/env python3
"""
Simple script to generate a larger text-to-animation with upscaling
"""
import argparse
import time
import torch
import numpy as np
from PIL import Image
import os
from tqdm import tqdm

def upscale_gif(input_path, output_path, target_width, target_height):
    """Upscale a GIF to target dimensions"""
    try:
        gif = Image.open(input_path)
        actual_w, actual_h = gif.size
        print(f"Original size: {actual_w}x{actual_h} → Target: {target_width}x{target_height}")
        
        if actual_w >= target_width and actual_h >= target_height:
            print("✅ Already at target size or larger")
            return input_path
        
        frames = []
        durations = []
        
        # Extract all frames
        try:
            while True:
                duration = gif.info.get('duration', 125)
                durations.append(duration)
                frame = gif.convert('RGB')
                upscaled_frame = frame.resize((target_width, target_height), Image.LANCZOS)
                frames.append(upscaled_frame)
                gif.seek(gif.tell() + 1)
        except EOFError:
            pass
        
        # Save upscaled GIF
        if frames:
            frames[0].save(output_path, save_all=True, append_images=frames[1:], 
                         duration=durations[0] if durations else 125, loop=0)
            
            # Show file sizes
            original_size = os.path.getsize(input_path)
            new_size = os.path.getsize(output_path)
            print(f"✅ Upscaled GIF saved: {output_path}")
            print(f"📊 Size: {original_size} bytes → {new_size} bytes")
            return output_path
        else:
            print("❌ No frames found")
            return input_path
            
    except Exception as e:
        print(f"❌ Upscaling error: {e}")
        return input_path

def main():
    parser = argparse.ArgumentParser(description="Generate text-to-animation with progress and auto-upscaling")
    parser.add_argument("--prompt", type=str, default="can you give me a generated clip of cs turning into ss")
    parser.add_argument("--width", type=int, default=512, help="Target width")
    parser.add_argument("--height", type=int, default=512, help="Target height")
    parser.add_argument("--frames", type=int, default=8, help="Number of frames")
    parser.add_argument("--out", type=str, default="animation.gif", help="Output GIF path")
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)
    
    # Adjust output path to be in output directory if not already specified
    if not args.out.startswith("output/"):
        args.out = f"output/{args.out}"
    
    print(f"🔍 Prompt: '{args.prompt}'")
    print(f"📏 Target size: {args.width}x{args.height}, {args.frames} frames")
    print("="*80)
    
    try:
        from models.text_to_animation import create_model
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"🔧 Device: {device}")
        
        print("📦 Creating model...")
        start_time = time.time()
        # Use smaller base resolution to avoid memory issues with VAE
        base_resolution = min(128, max(args.width, args.height) // 4)
        model = create_model(num_frames=args.frames, height=base_resolution, width=base_resolution)
        model = model.to(device)
        print(f"✅ Model ready in {time.time() - start_time:.1f}s (base resolution: {base_resolution}x{base_resolution})")
        
        # Generate
        print("🎬 Generating animation...")
        start_time = time.time()
        
        with torch.no_grad():
            result = model.generate(prompt=args.prompt)
        
        print(f"✅ Generation complete in {time.time() - start_time:.1f}s")
        print(f"Result shape: {result.shape}")
        
        # Save initial version
        temp_path = "temp_animation.gif"
        model.save_animation(result, temp_path, fps=8)
        
        # Check size and upscale if needed
        final_path = upscale_gif(temp_path, args.out, args.width, args.height)
        
        # Clean up temp file if different
        if final_path != temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        
        print(f"🎉 Final animation: {os.path.abspath(final_path)}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()