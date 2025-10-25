#!/usr/bin/env python3
"""
Poetry setup script for text-to-animation model with GPU support.
"""

import subprocess
import sys
import os
from pathlib import Path

def check_poetry():
    """Check if Poetry is installed."""
    try:
        result = subprocess.run(["poetry", "--version"], capture_output=True, text=True)
        print(f"✓ Poetry is installed: {result.stdout.strip()}")
        return True
    except FileNotFoundError:
        print("✗ Poetry is not installed")
        return False

def install_poetry():
    """Install Poetry."""
    print("Installing Poetry...")
    try:
        # Use the official Poetry installer
        subprocess.check_call([
            sys.executable, "-c",
            "import urllib.request; exec(urllib.request.urlopen('https://install.python-poetry.org').read())"
        ])
        print("✓ Poetry installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install Poetry: {e}")
        print("Please install Poetry manually: https://python-poetry.org/docs/#installation")
        return False

def check_cuda():
    """Check if CUDA is available."""
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ CUDA/GPU detected")
            return True
        else:
            print("⚠ No CUDA/GPU detected - will install CPU version")
            return False
    except FileNotFoundError:
        print("⚠ nvidia-smi not found - will install CPU version")
        return False

def setup_project_gpu():
    """Set up the project with GPU PyTorch."""
    print("Setting up project with GPU PyTorch...")
    
    try:
        # Install dependencies
        print("Installing dependencies with GPU support...")
        subprocess.check_call(["poetry", "install"])
        print("✓ Dependencies installed successfully!")
        
        # Show virtual environment path
        result = subprocess.run(["poetry", "env", "info", "--path"], capture_output=True, text=True)
        if result.returncode == 0:
            venv_path = result.stdout.strip()
            print(f"✓ Virtual environment created at: {venv_path}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to set up project: {e}")
        return False

def setup_project_cpu():
    """Set up project with CPU-only PyTorch"""
    print("Setting up project with CPU PyTorch...")
    print("Configuring for CPU-only installation...")
    
    try:
        # Install CPU PyTorch via pip in the poetry environment
        subprocess.run(['poetry', 'run', 'pip', 'install', 
                       'torch', 'torchvision', 'torchaudio', 
                       '--index-url', 'https://download.pytorch.org/whl/cpu'], 
                      check=True)
        
        # Install other dependencies
        subprocess.run(['poetry', 'install', '--only', 'main'], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to set up project: {e}")
        return False

def verify_pytorch():
    """Verify PyTorch installation and GPU availability."""
    print("Verifying PyTorch installation...")
    try:
        result = subprocess.run([
            "poetry", "run", "python", "-c",
            "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device count: {torch.cuda.device_count()}' if torch.cuda.is_available() else 'CPU only')"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✓ PyTorch verification:")
            print(result.stdout.strip())
            return True
        else:
            print(f"✗ PyTorch verification failed: {result.stderr}")
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"✗ PyTorch verification failed: {e}")
        return False

def create_sample_data():
    """Create sample data with Poetry."""
    print("Creating sample data...")
    try:
        subprocess.check_call([
            "poetry", "run", "python", "-c",
            "from utils.video_utils import create_dataset_sample; create_dataset_sample()"
        ])
        print("✓ Sample data created!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to create sample data: {e}")
        return False

def run_tests():
    """Run tests with Poetry."""
    print("Running tests...")
    try:
        subprocess.check_call(["poetry", "run", "python", "test_model.py"])
        print("✓ All tests passed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Tests failed: {e}")
        return False

def show_next_steps():
    """Show next steps for the user."""
    print("\n" + "="*50)
    print("🎉 Poetry GPU setup complete!")
    print("="*50)
    print("\nNext steps:")
    print("1. Activate the Poetry shell:")
    print("   poetry shell")
    print("\n2. Generate animations:")
    print("   poetry run python examples/generate_animation.py --prompt 'Your text here'")
    print("\n3. Train a model:")
    print("   poetry run python examples/train_model.py --create_sample")
    print("\n4. Open Jupyter notebook:")
    print("   poetry run jupyter notebook examples/text_to_animation_demo.ipynb")
    print("\n5. Run tests anytime:")
    print("   poetry run python test_model.py")
    print("\nUseful Poetry commands:")
    print("- poetry install          # Install dependencies")
    print("- poetry shell           # Activate virtual environment")
    print("- poetry run <command>   # Run command in virtual environment")
    print("- poetry add <package>   # Add new dependency")
    print("- poetry env info        # Show environment info")

def main():
    print("Text-to-Animation Model - Poetry GPU Setup")
    print("="*45)
    
    # Check if Poetry is installed
    if not check_poetry():
        print("\nInstalling Poetry...")
        if not install_poetry():
            print("Please install Poetry manually and run this script again.")
            sys.exit(1)
    
    # Check CUDA availability
    has_cuda = check_cuda()
    
    # Set up the project
    if has_cuda:
        if not setup_project_gpu():
            print("GPU setup failed, trying CPU fallback...")
            if not setup_project_cpu():
                print("Both GPU and CPU setup failed.")
                sys.exit(1)
    else:
        if not setup_project_cpu():
            print("CPU setup failed.")
            sys.exit(1)
    
    # Verify PyTorch installation
    if not verify_pytorch():
        print("Warning: PyTorch verification failed.")
    
    # Create sample data
    if not create_sample_data():
        print("Warning: Failed to create sample data. You can do this later.")
    
    # Run tests
    if not run_tests():
        print("Warning: Tests failed. The setup might have issues.")
    
    # Show next steps
    show_next_steps()

if __name__ == "__main__":
    main()