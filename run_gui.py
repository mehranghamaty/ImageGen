#!/usr/bin/env python3
"""
Simple launcher for the Animation GUI
"""

import os
import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Change to project directory
os.chdir(project_root)

# Import and run the GUI
from gui.animation_gui import main

if __name__ == "__main__":
    print("🎬 Starting Text-to-Animation GUI...")
    print(f"📁 Working directory: {os.getcwd()}")
    
    try:
        main()
    except Exception as e:
        print(f"❌ Error starting GUI: {e}")
        import traceback
        traceback.print_exc()