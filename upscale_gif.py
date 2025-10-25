#!/usr/bin/env python3
"""
Quick script to check and upscale the generated GIF
"""
import argparse
from PIL import Image
import os

def upscale_gif(input_path, output_path, target_width, target_height):
    """Upscale a GIF to target dimensions"""
    try:
        # Open the GIF
        gif = Image.open(input_path)
        print(f"Original GIF: {gif.size[0]}x{gif.size[1]} pixels")
        
        frames = []
        durations = []
        
        # Extract all frames
        try:
            while True:
                # Get frame duration
                duration = gif.info.get('duration', 100)
                durations.append(duration)
                
                # Convert frame to RGB and resize
                frame = gif.convert('RGB')
                upscaled_frame = frame.resize((target_width, target_height), Image.LANCZOS)
                frames.append(upscaled_frame)
                
                gif.seek(gif.tell() + 1)
        except EOFError:
            pass  # End of frames
        
        print(f"Extracted {len(frames)} frames")
        print(f"Upscaling to {target_width}x{target_height}")
        
        # Save upscaled GIF
        if frames:
            frames[0].save(
                output_path,
                save_all=True,
                append_images=frames[1:],
                duration=durations[0] if durations else 125,
                loop=0
            )
            print(f"✅ Upscaled GIF saved to {output_path}")
            
            # Check file sizes
            original_size = os.path.getsize(input_path)
            new_size = os.path.getsize(output_path)
            print(f"File size: {original_size} bytes → {new_size} bytes")
            
        else:
            print("❌ No frames found")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def main():
    parser = argparse.ArgumentParser(description="Upscale a GIF to larger dimensions")
    parser.add_argument("input", help="Input GIF path")
    parser.add_argument("--width", type=int, default=512, help="Target width")
    parser.add_argument("--height", type=int, default=512, help="Target height") 
    parser.add_argument("--output", help="Output path (default: input_upscaled.gif)")
    
    args = parser.parse_args()
    
    if not args.output:
        name, ext = os.path.splitext(args.input)
        args.output = f"{name}_upscaled{ext}"
    
    upscale_gif(args.input, args.output, args.width, args.height)

if __name__ == "__main__":
    main()