#!/usr/bin/env python3
"""
Quick test script to verify the tensor dimension fix
"""

import torch
import sys
from pathlib import Path

# Add project to path
sys.path.append(str(Path(__file__).parent))

from models.text_to_animation import create_model

def test_model_generation():
    """Test model generation with the fix"""
    
    print("🧪 Testing tensor dimension fix...")
    
    try:
        # Create a small model for testing
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        model = create_model(num_frames=4, height=32, width=32)
        model = model.to(device)
        
        print("✅ Model created successfully")
        
        # Test generation with a simple prompt
        print("Testing generation...")
        with torch.no_grad():
            animation = model.generate(
                "A simple test",
                num_frames=4,
                guidance_scale=7.5
            )
        
        print(f"✅ Generation successful! Animation shape: {animation.shape}")
        
        # Test with different parameters
        print("Testing with different parameters...")
        with torch.no_grad():
            animation2 = model.generate(
                "Another test",
                num_frames=8,
                guidance_scale=10.0
            )
        
        print(f"✅ Second generation successful! Animation shape: {animation2.shape}")
        print("🎉 All tests passed! The fix works correctly.")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model_generation()
    if success:
        print("\n🚀 GUI should now work properly!")
        print("You can run: make gui")
    else:
        print("\n❌ There are still issues to resolve.")
        sys.exit(1)