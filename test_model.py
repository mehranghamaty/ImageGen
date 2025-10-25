#!/usr/bin/env python3
"""
Simple test script to verify the text-to-animation model works correctly.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not available")
        return False
    
    try:
        from models.text_to_animation import TextToAnimationModel, create_model
        print("✓ Text-to-animation model")
    except ImportError as e:
        print(f"✗ Text-to-animation model: {e}")
        return False
    
    try:
        from utils.video_utils import create_simple_animation, frames_to_gif
        print("✓ Video utilities")
    except ImportError as e:
        print(f"✗ Video utilities: {e}")
        return False
    
    try:
        from training.trainer import VideoDataset, VideoTrainer
        print("✓ Training components")
    except ImportError as e:
        print(f"✗ Training components: {e}")
        return False
    
    return True

def test_model_creation():
    """Test model creation."""
    print("\nTesting model creation...")
    
    try:
        from models.text_to_animation import create_model
        import torch
        
        model = create_model(num_frames=4, height=32, width=32)
        print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Test text encoding
        text_embeddings = model.encode_text("test prompt")
        print(f"✓ Text encoding: {text_embeddings.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def test_video_utils():
    """Test video utility functions."""
    print("\nTesting video utilities...")
    
    try:
        from utils.video_utils import create_simple_animation, frames_to_gif
        
        # Create sample animation
        frames = create_simple_animation(width=32, height=32, num_frames=8, animation_type="circle")
        print(f"✓ Created animation with {len(frames)} frames")
        
        # Save as GIF
        frames_to_gif(frames, "test_animation.gif", fps=4)
        print("✓ Saved test animation as GIF")
        
        return True
        
    except Exception as e:
        print(f"✗ Video utilities test failed: {e}")
        return False

def test_dataset():
    """Test dataset creation."""
    print("\nTesting dataset...")
    
    try:
        from utils.video_utils import create_dataset_sample
        from training.trainer import VideoDataset
        
        # Create sample dataset
        sample_dir = create_dataset_sample()
        print(f"✓ Created sample dataset in {sample_dir}")
        
        # Create dataset object
        dataset = VideoDataset(
            data_dir=sample_dir,
            annotations_file=f"{sample_dir}/annotations.json",
            num_frames=8,
            height=32,
            width=32
        )
        print(f"✓ Dataset loaded with {len(dataset)} samples")
        
        # Test sample loading
        sample = dataset[0]
        print(f"✓ Sample loaded: {sample['text']}, video shape: {sample['video'].shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Dataset test failed: {e}")
        return False

def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("Text-to-Animation Model Test Suite")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Model Creation Test", test_model_creation),
        ("Video Utils Test", test_video_utils),
        ("Dataset Test", test_dataset),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * 30)
        if test_func():
            passed += 1
            print(f"✓ {test_name} PASSED")
        else:
            print(f"✗ {test_name} FAILED")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    print("=" * 50)
    
    if passed == total:
        print("🎉 All tests passed! The model is ready to use.")
        print("\nNext steps:")
        print("1. Run 'python examples/generate_animation.py --create-sample' to create data")
        print("2. Run 'python examples/generate_animation.py --demo' for multiple examples")
        print("3. Open 'examples/text_to_animation_demo.ipynb' for interactive demo")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Make sure you're in the project root directory")

if __name__ == "__main__":
    run_all_tests()