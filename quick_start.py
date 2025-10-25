#!/usr/bin/env python3
"""
Quick start script for the text-to-animation model.
This script provides an easy way to get started with the model.
"""

import os
import sys
import subprocess
from pathlib import Path

def install_dependencies():
    """Install required dependencies using Poetry with GPU support."""
    print("Installing dependencies with Poetry (GPU version)...")
    
    # Check if Poetry is installed
    try:
        subprocess.check_call(["poetry", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Poetry not found. Installing Poetry...")
        try:
            # Install Poetry
            subprocess.check_call([
                sys.executable, "-c",
                "import urllib.request; exec(urllib.request.urlopen('https://install.python-poetry.org').read())"
            ])
            print("Poetry installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error installing Poetry: {e}")
            print("Please install Poetry manually: https://python-poetry.org/docs/#installation")
            return False
    
    try:
        # Check for CUDA/GPU
        try:
            subprocess.check_call(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("✓ GPU detected - installing with CUDA support")
            # Install dependencies with Poetry
            subprocess.check_call(["poetry", "install"])
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("⚠ No GPU detected - installing CPU version")
            # Install CPU version
            subprocess.check_call([
                "poetry", "add", "torch", "torchvision", "torchaudio",
                "--index", "https://download.pytorch.org/whl/cpu"
            ])
            subprocess.check_call(["poetry", "install"])
        
        print("Dependencies installed successfully with Poetry!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies with Poetry: {e}")
        print("Falling back to pip installation...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("Dependencies installed successfully with pip!")
            return True
        except subprocess.CalledProcessError as e2:
            print(f"Error installing with pip: {e2}")
            return False

def create_sample_data():
    """Create sample dataset."""
    print("Creating sample dataset...")
    try:
        from utils.video_utils import create_dataset_sample
        sample_dir = create_dataset_sample()
        print(f"Sample dataset created at: {sample_dir}")
        return True
    except ImportError as e:
        print(f"Error creating sample data: {e}")
        print("Please install dependencies first.")
        return False

def run_quick_demo():
    """Run a quick demonstration."""
    print("Running quick demonstration...")
    
    # Check if we're in a Poetry environment
    poetry_env = os.environ.get('POETRY_ACTIVE') or os.path.exists('pyproject.toml')
    
    if poetry_env:
        print("Poetry environment detected. Running demo with Poetry...")
        try:
            # Run the demo through Poetry
            subprocess.check_call([
                "poetry", "run", "python", "-c", """
import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from models.text_to_animation import create_model

# Create model
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

model = create_model(num_frames=8, height=32, width=32)
model = model.to(device)
model.eval()

# Generate a simple animation
prompt = "A simple moving object"
print(f"Generating animation for: '{prompt}'")

with torch.no_grad():
    animation = model.generate(
        prompt=prompt,
        num_frames=8,
        guidance_scale=5.0
    )

# Save animation
output_path = "demo_animation.gif"
model.save_animation(animation, output_path, fps=4)
print(f"Demo animation saved to: {output_path}")
"""
            ])
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error running demo with Poetry: {e}")
            return False
    else:
        # Original implementation for non-Poetry environments
        try:
            import torch
            from models.text_to_animation import create_model
            
            # Create model
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Using device: {device}")
            if torch.cuda.is_available():
                print(f"GPU: {torch.cuda.get_device_name(0)}")
            
            model = create_model(num_frames=8, height=32, width=32)
            model = model.to(device)
            model.eval()
            
            # Generate a simple animation
            prompt = "A simple moving object"
            print(f"Generating animation for: '{prompt}'")
            
            with torch.no_grad():
                animation = model.generate(
                    prompt=prompt,
                    num_frames=8,
                    guidance_scale=5.0
                )
            
            # Save animation
            output_path = "demo_animation.gif"
            model.save_animation(animation, output_path, fps=4)
            print(f"Demo animation saved to: {output_path}")
            
            return True
            
        except ImportError as e:
            print(f"Error running demo: {e}")
            print("Please install dependencies first.")
            return False
        except Exception as e:
            print(f"Error during demo: {e}")
            return False

def show_usage():
    """Show usage instructions."""
    print("""
Text-to-Animation Model - Quick Start

Available commands:
    python quick_start.py install    - Install dependencies with Poetry (GPU version)
    python quick_start.py sample     - Create sample dataset
    python quick_start.py demo       - Run quick demo
    python quick_start.py all        - Do all of the above
    python quick_start.py help       - Show this help

Poetry Usage:
    poetry install                   - Install dependencies
    poetry run python examples/generate_animation.py  - Generate animations
    poetry run python examples/train_model.py         - Train model
    poetry run jupyter notebook examples/text_to_animation_demo.ipynb

Make commands (if available):
    make setup                       - Complete GPU setup
    make demo                        - Run demo
    make gpu-check                   - Check GPU availability
    make generate PROMPT="text"      - Generate animation

Example usage:
    1. Install with Poetry:     python quick_start.py install
    2. Create sample data:      python quick_start.py sample  
    3. Run demo:               python quick_start.py demo

Or do everything at once:
    python quick_start.py all

For more advanced usage, see:
    - examples/generate_animation.py  - Generate animations from text
    - examples/train_model.py         - Train the model
    - examples/text_to_animation_demo.ipynb - Jupyter notebook demo
    """)

def main():
    if len(sys.argv) < 2:
        show_usage()
        return
    
    command = sys.argv[1].lower()
    
    if command == "help":
        show_usage()
    
    elif command == "install":
        install_dependencies()
    
    elif command == "sample":
        create_sample_data()
    
    elif command == "demo":
        run_quick_demo()
    
    elif command == "all":
        print("=== Running complete setup ===")
        if install_dependencies():
            if create_sample_data():
                run_quick_demo()
                print("\n=== Setup complete! ===")
                print("You can now:")
                print("1. Check the generated demo_animation.gif")
                print("2. Run examples/generate_animation.py for more features")
                print("3. Open examples/text_to_animation_demo.ipynb for interactive demo")
            else:
                print("Failed to create sample data")
        else:
            print("Failed to install dependencies")
    
    else:
        print(f"Unknown command: {command}")
        show_usage()

if __name__ == "__main__":
    main()