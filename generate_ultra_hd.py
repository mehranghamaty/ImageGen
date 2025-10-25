#!/usr/bin/env python3
"""
Generate ultra-high resolution animations by using the model at maximum native resolution
"""
import argparse
import time
import torch
from models.text_to_animation import create_model
from PIL import Image
import os

def generate_ultra_hd(prompt, target_width=1024, target_height=1024, frames=8):
    """Generate animation at maximum native resolution then upscale"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Device: {device}")
    
    # Create model at highest practical resolution
    # Use 512 as base - this will give us 64x64 latents minimum
    base_res = 512
    print(f"📦 Creating model at {base_res}x{base_res} base resolution...")
    
    start = time.time()
    model = create_model(num_frames=frames, height=base_res, width=base_res)
    model = model.to(device)
    print(f"✅ Model ready in {time.time() - start:.1f}s")
    
    # Generate
    print("🎬 Generating high-resolution animation...")
    start = time.time()
    
    with torch.no_grad():
        result = model.generate(prompt=prompt)
    
    gen_time = time.time() - start
    print(f"✅ Generation complete in {gen_time:.1f}s")
    print(f"Result shape: {result.shape}")
    
    # Save at native resolution first
    native_path = "native_res.gif"
    model.save_animation(result, native_path, fps=8)
    
    # Check native size
    native_gif = Image.open(native_path)
    native_w, native_h = native_gif.size
    print(f"Native generation size: {native_w}x{native_h}")
    
    if native_w >= target_width and native_h >= target_height:
        print("✅ Already at target resolution!")
        return native_path
    
    # Upscale to target resolution
    print(f"🔧 Upscaling to {target_width}x{target_height}...")
    
    frames = []
    durations = []
    
    try:
        while True:
            duration = native_gif.info.get('duration', 125)
            durations.append(duration)
            frame = native_gif.convert('RGB')
            upscaled_frame = frame.resize((target_width, target_height), Image.LANCZOS)
            frames.append(upscaled_frame)
            native_gif.seek(native_gif.tell() + 1)
    except EOFError:
        pass
    
    # Save ultra HD version
    ultra_hd_path = f"ultra_hd_{target_width}x{target_height}.gif"
    if frames:
        frames[0].save(ultra_hd_path, save_all=True, append_images=frames[1:], 
                     duration=durations[0] if durations else 125, loop=0)
        
        # File size comparison
        native_size = os.path.getsize(native_path)
        hd_size = os.path.getsize(ultra_hd_path)
        print(f"✅ Ultra HD saved: {ultra_hd_path}")
        print(f"📊 {native_w}x{native_h} ({native_size} bytes) → {target_width}x{target_height} ({hd_size} bytes)")
        
        # Clean up
        os.remove(native_path)
        return ultra_hd_path
    else:
        print("❌ Failed to upscale")
        return native_path

def main():
    parser = argparse.ArgumentParser(description="Generate ultra-high resolution animations")
    parser.add_argument("--prompt", type=str, default="can you give me a generated clip of cs turning into ss")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024) 
    parser.add_argument("--frames", type=int, default=8)
    
    args = parser.parse_args()
    
    print(f"🎯 Ultra HD Animation: {args.width}x{args.height}")
    print(f"📝 Prompt: '{args.prompt}'")
    print("="*80)
    
    try:
        output_path = generate_ultra_hd(args.prompt, args.width, args.height, args.frames)
        print(f"🎉 Final output: {os.path.abspath(output_path)}")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()