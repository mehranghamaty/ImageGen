#!/usr/bin/env python3
"""
Quick test of the fix
"""

import torch
import sys
from pathlib import Path

# Add project to path
sys.path.append(str(Path(__file__).parent))

def test_text_encoding_fix():
    """Test the updated text encoding method"""
    print("🔍 Testing Updated Text Encoding Method")
    
    try:
        from models.text_to_animation import TextEncoder
        
        print("Creating text encoder...")
        text_encoder = TextEncoder()
        
        # Test the problematic prompt
        prompt = "can you give me a black and white animation of c's turning into ss"
        print(f"Testing prompt: '{prompt}'")
        
        # Test processing both texts together (the new approach)
        print("\n📝 Processing both texts together...")
        all_prompts = ["", prompt]  # unconditional + conditional
        all_embeddings = text_encoder(all_prompts)
        
        print(f"All embeddings shape: {all_embeddings.shape}")
        
        # Split back
        uncond_embeddings = all_embeddings[:1]
        text_embeddings = all_embeddings[1:]
        
        print(f"Unconditional embeddings shape: {uncond_embeddings.shape}")
        print(f"Text embeddings shape: {text_embeddings.shape}")
        
        # Test concatenation
        combined = torch.cat([uncond_embeddings, text_embeddings], dim=0)
        print(f"Combined embeddings shape: {combined.shape}")
        
        print("✅ Text encoding fix working correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Text encoding fix failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_full_generation():
    """Test full generation with the fix"""
    print("\n🎬 Testing Full Generation")
    
    try:
        from models.text_to_animation import create_model
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        print("Creating small model for testing...")
        model = create_model(num_frames=4, height=32, width=32)
        model = model.to(device)
        
        prompt = "can you give me a black and white animation of c's turning into ss"
        print(f"Testing prompt: '{prompt}'")
        
        print("Generating animation...")
        with torch.no_grad():
            animation = model.generate(
                prompt,
                num_frames=4,
                guidance_scale=7.5
            )
        
        print(f"✅ Generation successful! Animation shape: {animation.shape}")
        return True
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🧪 Quick Fix Test")
    print("=" * 30)
    
    # Test the text encoding fix
    if test_text_encoding_fix():
        print("\n🚀 Text encoding fix works!")
        
        # Test full generation
        if test_full_generation():
            print("\n🎉 Everything working! GUI should work now.")
        else:
            print("\n⚠️  Text encoding fixed, but generation still has issues.")
    else:
        print("\n❌ Text encoding fix failed.")