#!/usr/bin/env python3
"""
Example script for generating animations from text prompts.
This script demonstrates how to use the TextToAnimationModel.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.text_to_animation import TextToAnimationModel, create_model
from utils.video_utils import tensor_to_video, create_dataset_sample
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Generate animation from text")
    parser.add_argument("--prompt", type=str, default="A cat walking in the rain", 
                       help="Text prompt for animation generation")
    parser.add_argument("--output", type=str, default="output.gif",
                       help="Output file path")
    parser.add_argument("--num_frames", type=int, default=16,
                       help="Number of frames in the animation")
    parser.add_argument("--height", type=int, default=64,
                       help="Height of the animation")
    parser.add_argument("--width", type=int, default=64,
                       help="Width of the animation")
    parser.add_argument("--fps", type=int, default=8,
                       help="Frames per second")
    parser.add_argument("--guidance_scale", type=float, default=7.5,
                       help="Guidance scale for generation")
    parser.add_argument("--model_path", type=str, default=None,
                       help="Path to trained model checkpoint")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (cuda/cpu/auto)")
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Using device: {device}")
    print(f"Generating animation for prompt: '{args.prompt}'")
    
    # Create model
    model = create_model(
        num_frames=args.num_frames,
        height=args.height,
        width=args.width
    )
    model = model.to(device)
    
    # Load trained weights if provided
    if args.model_path and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}")
        checkpoint = torch.load(args.model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Using untrained model (will generate random-looking animations)")
    
    model.eval()
    
    # Generate animation
    print("Generating animation...")
    with torch.no_grad():
        animation = model.generate(
            prompt=args.prompt,
            num_frames=args.num_frames,
            guidance_scale=args.guidance_scale
        )
    
    # Save animation
    print(f"Saving animation to {args.output}")
    model.save_animation(animation, args.output, fps=args.fps)
    
    print("Animation generation completed!")

def demo_multiple_prompts():
    """Generate animations for multiple prompts."""
    prompts = [
        "A cat walking slowly",
        "Rain falling gently", 
        "A tree swaying in the wind",
        "Clouds moving across the sky",
        "A bird flying gracefully",
        "Water flowing in a river",
        "A person walking down the street",
        "Smoke rising from a chimney",
        "A ball bouncing up and down",
        "Leaves falling from a tree"
    ]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create model
    model = create_model(num_frames=16, height=64, width=64)
    model = model.to(device)
    model.eval()
    
    # Create output directory
    output_dir = Path("generated_animations")
    output_dir.mkdir(exist_ok=True)
    
    print("Generating animations for multiple prompts...")
    
    for i, prompt in enumerate(prompts):
        print(f"\nGenerating {i+1}/{len(prompts)}: '{prompt}'")
        
        with torch.no_grad():
            animation = model.generate(
                prompt=prompt,
                num_frames=16,
                guidance_scale=7.5
            )
        
        # Save animation
        output_path = output_dir / f"animation_{i+1:02d}_{prompt.replace(' ', '_')[:20]}.gif"
        model.save_animation(animation, str(output_path), fps=8)
        print(f"Saved: {output_path}")
    
    print(f"\nAll animations saved to {output_dir}")

def create_sample_data():
    """Create sample dataset for training."""
    print("Creating sample dataset...")
    sample_dir = create_dataset_sample()
    print(f"Sample dataset created in: {sample_dir}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        demo_multiple_prompts()
    elif len(sys.argv) > 1 and sys.argv[1] == "--create-sample":
        create_sample_data()
    else:
        main()