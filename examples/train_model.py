#!/usr/bin/env python3
"""
Training script for the text-to-animation model.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.text_to_animation import create_model
from training.trainer import VideoTrainer, VideoDataset, create_sample_dataset
from utils.video_utils import create_dataset_sample
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Train text-to-animation model")
    parser.add_argument("--data_dir", type=str, default="sample_data",
                       help="Directory containing training videos")
    parser.add_argument("--annotations", type=str, default="sample_data/annotations.json",
                       help="Path to annotations file")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--num_frames", type=int, default=16,
                       help="Number of frames per video")
    parser.add_argument("--height", type=int, default=64,
                       help="Video height")
    parser.add_argument("--width", type=int, default=64,
                       help="Video width")
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                       help="Directory to save checkpoints")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (cuda/cpu/auto)")
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    parser.add_argument("--create_sample", action="store_true",
                       help="Create sample dataset before training")
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Create sample dataset if requested
    if args.create_sample:
        print("Creating sample dataset...")
        if not os.path.exists(args.data_dir):
            create_dataset_sample()
            # Update paths to point to created sample data
            args.data_dir = "sample_data"
            args.annotations = "sample_data/annotations.json"
    
    # Check if data exists
    if not os.path.exists(args.data_dir):
        print(f"Data directory {args.data_dir} does not exist!")
        print("Use --create_sample to create a sample dataset")
        return
    
    if not os.path.exists(args.annotations):
        print(f"Annotations file {args.annotations} does not exist!")
        return
    
    print(f"Loading dataset from {args.data_dir}")
    
    # Create dataset
    dataset = VideoDataset(
        data_dir=args.data_dir,
        annotations_file=args.annotations,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width
    )
    
    print(f"Dataset loaded with {len(dataset)} samples")
    
    # Split dataset (simple 80/20 split)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    print(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    # Create model
    model = create_model(
        num_frames=args.num_frames,
        height=args.height,
        width=args.width
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create trainer
    trainer = VideoTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        device=device,
        save_dir=args.save_dir,
        use_wandb=args.use_wandb
    )
    
    print("Starting training...")
    trainer.train()
    print("Training completed!")

def quick_test():
    """Quick test with minimal dataset."""
    print("Running quick test...")
    
    # Create minimal sample dataset
    if not os.path.exists("test_data"):
        create_sample_dataset("test_data", num_samples=10)
    
    # Create dataset
    dataset = VideoDataset(
        data_dir="test_data",
        annotations_file="test_data/annotations.json",
        num_frames=8,  # Smaller for quick test
        height=32,
        width=32
    )
    
    # Create small model
    model = create_model(num_frames=8, height=32, width=32)
    
    # Quick training
    trainer = VideoTrainer(
        model=model,
        train_dataset=dataset,
        batch_size=1,
        learning_rate=1e-3,
        num_epochs=5,  # Few epochs for quick test
        device="cpu",  # Use CPU for quick test
        save_dir="test_checkpoints"
    )
    
    trainer.train()
    print("Quick test completed!")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quick-test":
        quick_test()
    else:
        main()