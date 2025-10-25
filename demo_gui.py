#!/usr/bin/env python3
"""
Demo script to test the GUI with sample prompts
"""

import time
import os
import sys
from pathlib import Path

# Add project to path
sys.path.append(str(Path(__file__).parent))

def test_gui_functionality():
    """Test basic GUI functionality without actually opening the GUI"""
    
    print("🎬 Testing GUI Components...")
    
    try:
        # Test model import
        print("📦 Testing model import...")
        from models.text_to_animation import create_model
        print("✅ Model import successful")
        
        # Test GUI import
        print("🖥️ Testing GUI imports...")
        import tkinter as tk
        from PIL import Image, ImageTk
        import torch
        print("✅ GUI dependencies available")
        
        # Test model creation
        print("🧠 Testing model creation...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        model = create_model(num_frames=8, height=32, width=32)
        model = model.to(device)
        print(f"✅ Model created with {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
        
        print("\n🎉 All components working!")
        print("\n🚀 You can now run the GUI with:")
        print("   make gui")
        print("   or")
        print("   poetry run python run_gui.py")
        print("   or")
        print("   ./launch_gui.sh")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def suggest_prompts():
    """Suggest some creative prompts for testing"""
    
    prompts = [
        "A cat walking in the rain",
        "Clouds moving across the sky",
        "A flower blooming in spring",
        "Waves crashing on a beach",
        "A bird flying through clouds",
        "Fire flickering in darkness",
        "Smoke rising from a chimney",
        "A tree swaying in the wind",
        "Stars twinkling in the night",
        "A butterfly dancing in air"
    ]
    
    print("\n💡 Suggested prompts to try in the GUI:")
    print("=" * 50)
    for i, prompt in enumerate(prompts, 1):
        print(f"{i:2d}. {prompt}")
    
    print("\n📝 Tips for best results:")
    print("• Keep prompts simple and descriptive")
    print("• Focus on movement and motion")
    print("• Start with 8-16 frames for quick testing")
    print("• Use guidance scale 7.5 for balanced results")
    print("• Higher guidance (10-15) for more detailed animations")

if __name__ == "__main__":
    print("🎬 Text-to-Animation GUI Demo")
    print("=" * 40)
    
    if test_gui_functionality():
        suggest_prompts()
        
        print("\n🎮 Ready to create animations!")
        
        # Ask if user wants to launch GUI
        try:
            response = input("\nLaunch GUI now? (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                print("🚀 Launching GUI...")
                os.system("poetry run python run_gui.py")
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
    else:
        print("\n❌ Setup incomplete. Please check the installation.")
        sys.exit(1)