#!/usr/bin/env python3
"""
GUI Application for Text-to-Animation Generation
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import torch
import threading
import os
import sys
from pathlib import Path

# Add the parent directory to path for importing our model
sys.path.append(str(Path(__file__).parent.parent))

from models.text_to_animation import create_model
import numpy as np


class AnimationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Text-to-Animation Generator")
        self.root.geometry("800x700")
        self.root.configure(bg='#2b2b2b')
        
        # Model variables
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.current_animation = None
        self.animation_frames = []
        self.animation_playing = False
        
        # Create GUI elements
        self.create_widgets()
        self.load_model()
        
    def create_widgets(self):
        """Create all GUI widgets."""
        
        # Title
        title_label = tk.Label(
            self.root,
            text="🎬 Text-to-Animation Generator",
            font=("Arial", 20, "bold"),
            bg='#2b2b2b',
            fg='#ffffff'
        )
        title_label.pack(pady=10)
        
        # Device info
        device_label = tk.Label(
            self.root,
            text=f"Device: {self.device.upper()}",
            font=("Arial", 12),
            bg='#2b2b2b',
            fg='#00ff00' if self.device == 'cuda' else '#ffff00'
        )
        device_label.pack()
        
        # Input frame
        input_frame = tk.Frame(self.root, bg='#2b2b2b')
        input_frame.pack(fill='x', padx=20, pady=10)
        
        tk.Label(
            input_frame,
            text="Enter your prompt:",
            font=("Arial", 12, "bold"),
            bg='#2b2b2b',
            fg='#ffffff'
        ).pack(anchor='w')
        
        # Text input
        self.prompt_entry = tk.Text(
            input_frame,
            height=3,
            width=70,
            font=("Arial", 11),
            wrap=tk.WORD,
            bg='#404040',
            fg='#ffffff',
            insertbackground='#ffffff'
        )
        self.prompt_entry.pack(fill='x', pady=5)
        
        # Generation parameters frame
        params_frame = tk.Frame(self.root, bg='#2b2b2b')
        params_frame.pack(fill='x', padx=20, pady=5)
        
        # Parameters
        tk.Label(
            params_frame,
            text="Parameters:",
            font=("Arial", 12, "bold"),
            bg='#2b2b2b',
            fg='#ffffff'
        ).grid(row=0, column=0, sticky='w', columnspan=4)
        
        # Number of frames
        tk.Label(
            params_frame,
            text="Frames:",
            bg='#2b2b2b',
            fg='#ffffff'
        ).grid(row=1, column=0, sticky='w', padx=(0, 5))
        
        self.frames_var = tk.IntVar(value=16)
        frames_spin = tk.Spinbox(
            params_frame,
            from_=4,
            to=32,
            textvariable=self.frames_var,
            width=5,
            bg='#404040',
            fg='#ffffff'
        )
        frames_spin.grid(row=1, column=1, sticky='w', padx=(0, 20))
        
        # Guidance scale
        tk.Label(
            params_frame,
            text="Guidance:",
            bg='#2b2b2b',
            fg='#ffffff'
        ).grid(row=1, column=2, sticky='w', padx=(0, 5))
        
        self.guidance_var = tk.DoubleVar(value=7.5)
        guidance_spin = tk.Spinbox(
            params_frame,
            from_=1.0,
            to=15.0,
            increment=0.5,
            textvariable=self.guidance_var,
            width=5,
            bg='#404040',
            fg='#ffffff'
        )
        guidance_spin.grid(row=1, column=3, sticky='w')
        
        # Control buttons frame
        controls_frame = tk.Frame(self.root, bg='#2b2b2b')
        controls_frame.pack(fill='x', padx=20, pady=10)
        
        # Generate button
        self.generate_btn = tk.Button(
            controls_frame,
            text="🎬 Generate Animation",
            command=self.generate_animation,
            font=("Arial", 12, "bold"),
            bg='#4CAF50',
            fg='white',
            width=20,
            height=2
        )
        self.generate_btn.pack(side='left', padx=(0, 10))
        
        # Save button
        self.save_btn = tk.Button(
            controls_frame,
            text="💾 Save as GIF",
            command=self.save_animation,
            font=("Arial", 12, "bold"),
            bg='#2196F3',
            fg='white',
            width=15,
            height=2,
            state='disabled'
        )
        self.save_btn.pack(side='left', padx=(0, 10))
        
        # Play/Pause button
        self.play_btn = tk.Button(
            controls_frame,
            text="▶️ Play",
            command=self.toggle_animation,
            font=("Arial", 12, "bold"),
            bg='#FF9800',
            fg='white',
            width=10,
            height=2,
            state='disabled'
        )
        self.play_btn.pack(side='left')
        
        # Progress bar
        self.progress = ttk.Progressbar(
            self.root,
            mode='indeterminate',
            style='TProgressbar'
        )
        self.progress.pack(fill='x', padx=20, pady=5)
        
        # Status label
        self.status_label = tk.Label(
            self.root,
            text="Ready to generate animations",
            font=("Arial", 10),
            bg='#2b2b2b',
            fg='#888888'
        )
        self.status_label.pack(pady=5)
        
        # Animation display frame
        display_frame = tk.Frame(self.root, bg='#1a1a1a', relief='sunken', bd=2)
        display_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Animation canvas
        self.canvas = tk.Canvas(
            display_frame,
            width=400,
            height=400,
            bg='#1a1a1a',
            highlightthickness=0
        )
        self.canvas.pack(expand=True)
        
        # Initial placeholder
        self.canvas.create_text(
            200, 200,
            text="Animation will appear here",
            font=("Arial", 14),
            fill='#666666'
        )
        
    def load_model(self):
        """Load the text-to-animation model."""
        def load():
            try:
                self.status_label.config(text="Loading model...")
                self.progress.start()
                
                # Create model with reasonable parameters for GUI
                self.model = create_model(
                    num_frames=16,
                    height=64,
                    width=64
                )
                self.model = self.model.to(self.device)
                
                self.status_label.config(text=f"Model loaded successfully on {self.device}")
                self.progress.stop()
                self.generate_btn.config(state='normal')
                
            except Exception as e:
                self.progress.stop()
                self.status_label.config(text=f"Error loading model: {str(e)}")
                messagebox.showerror("Model Error", f"Failed to load model:\n{str(e)}")
        
        # Load model in background thread
        threading.Thread(target=load, daemon=True).start()
        
    def generate_animation(self):
        """Generate animation from text prompt."""
        prompt = self.prompt_entry.get("1.0", tk.END).strip()
        
        if not prompt:
            messagebox.showwarning("No Prompt", "Please enter a text prompt")
            return
            
        if self.model is None:
            messagebox.showerror("Model Error", "Model not loaded yet")
            return
        
        def generate():
            try:
                self.generate_btn.config(state='disabled')
                self.status_label.config(text="Generating animation...")
                self.progress.start()
                
                # Generate animation
                with torch.no_grad():
                    animation = self.model.generate(
                        prompt,
                        num_frames=self.frames_var.get(),
                        guidance_scale=self.guidance_var.get()
                    )
                
                # Convert to displayable format
                self.current_animation = animation
                self.prepare_animation_frames(animation)
                
                self.status_label.config(text="Animation generated successfully!")
                self.progress.stop()
                self.generate_btn.config(state='normal')
                self.save_btn.config(state='normal')
                self.play_btn.config(state='normal')
                
                # Start playing animation
                self.play_animation()
                
            except Exception as e:
                self.progress.stop()
                self.generate_btn.config(state='normal')
                error_msg = str(e)
                self.status_label.config(text=f"Generation failed: {error_msg}")
                
                # Show detailed error for debugging
                detailed_error = f"Generation Error:\n{error_msg}\n\nTensor shapes debug info:"
                if 'size' in error_msg.lower() or 'dimension' in error_msg.lower():
                    detailed_error += f"\nThis appears to be a tensor dimension mismatch."
                    detailed_error += f"\nPrompt: '{prompt}'"
                    detailed_error += f"\nFrames: {self.frames_var.get()}"
                    detailed_error += f"\nGuidance: {self.guidance_var.get()}"
                
                messagebox.showerror("Generation Error", detailed_error)
        
        # Generate in background thread
        threading.Thread(target=generate, daemon=True).start()
        
    def prepare_animation_frames(self, animation):
        """Convert animation tensor to displayable frames."""
        self.animation_frames = []
        
        # Convert from tensor to numpy
        if isinstance(animation, torch.Tensor):
            animation = animation.cpu().numpy()
        
        # Handle different tensor shapes
        if animation.ndim == 5:  # (batch, frames, channels, height, width)
            animation = animation[0]  # Take first batch
        if animation.ndim == 4 and animation.shape[1] == 3:  # (frames, channels, height, width)
            animation = animation.transpose(0, 2, 3, 1)  # (frames, height, width, channels)
        elif animation.ndim == 4 and animation.shape[-1] == 3:  # Already correct
            pass
        else:
            # Assume grayscale and convert
            if animation.ndim == 3:  # (frames, height, width)
                animation = np.expand_dims(animation, -1)  # Add channel dim
                animation = np.repeat(animation, 3, axis=-1)  # Convert to RGB
        
        # Normalize to 0-255
        animation = np.clip(animation * 255, 0, 255).astype(np.uint8)
        
        # Resize frames for display
        target_size = (256, 256)
        
        for frame in animation:
            img = Image.fromarray(frame)
            img = img.resize(target_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.animation_frames.append(photo)
    
    def play_animation(self):
        """Play the animation in the canvas."""
        if not self.animation_frames:
            return
            
        self.animation_playing = True
        self.play_btn.config(text="⏸️ Pause")
        self.animate_frame(0)
    
    def animate_frame(self, frame_idx):
        """Display a single frame of the animation."""
        if not self.animation_playing or not self.animation_frames:
            return
            
        # Clear canvas and display frame
        self.canvas.delete("all")
        
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:  # Canvas is properly initialized
            x = canvas_width // 2
            y = canvas_height // 2
            
            self.canvas.create_image(
                x, y,
                image=self.animation_frames[frame_idx],
                anchor='center'
            )
        
        # Schedule next frame
        next_frame = (frame_idx + 1) % len(self.animation_frames)
        self.root.after(100, lambda: self.animate_frame(next_frame))  # ~10 FPS
    
    def toggle_animation(self):
        """Toggle animation play/pause."""
        if self.animation_playing:
            self.animation_playing = False
            self.play_btn.config(text="▶️ Play")
        else:
            self.play_animation()
    
    def save_animation(self):
        """Save the current animation as a GIF file."""
        if self.current_animation is None:
            messagebox.showwarning("No Animation", "Generate an animation first")
            return
        
        # Ask for save location
        filename = filedialog.asksaveasfilename(
            defaultextension=".gif",
            filetypes=[("GIF files", "*.gif"), ("All files", "*.*")],
            title="Save Animation as GIF"
        )
        
        if not filename:
            return
        
        try:
            self.status_label.config(text="Saving GIF...")
            
            # Convert animation to PIL images
            animation = self.current_animation
            if isinstance(animation, torch.Tensor):
                animation = animation.cpu().numpy()
            
            # Handle tensor dimensions
            if animation.ndim == 5:
                animation = animation[0]
            if animation.ndim == 4 and animation.shape[1] == 3:
                animation = animation.transpose(0, 2, 3, 1)
            elif animation.ndim == 3:
                animation = np.expand_dims(animation, -1)
                animation = np.repeat(animation, 3, axis=-1)
            
            # Normalize and convert to PIL images
            animation = np.clip(animation * 255, 0, 255).astype(np.uint8)
            
            pil_frames = []
            for frame in animation:
                pil_frames.append(Image.fromarray(frame))
            
            # Save as GIF
            pil_frames[0].save(
                filename,
                save_all=True,
                append_images=pil_frames[1:],
                duration=100,  # 100ms per frame = 10 FPS
                loop=0
            )
            
            self.status_label.config(text=f"Saved: {os.path.basename(filename)}")
            messagebox.showinfo("Success", f"Animation saved successfully!\n{filename}")
            
        except Exception as e:
            self.status_label.config(text="Save failed")
            messagebox.showerror("Save Error", f"Failed to save animation:\n{str(e)}")


def main():
    """Main function to run the GUI."""
    root = tk.Tk()
    
    # Configure ttk style
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('TProgressbar', background='#4CAF50')
    
    app = AnimationGUI(root)
    
    # Center the window
    root.update_idletasks()
    x = (root.winfo_screenwidth() - root.winfo_width()) // 2
    y = (root.winfo_screenheight() - root.winfo_height()) // 2
    root.geometry(f"+{x}+{y}")
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nGUI closed by user")


if __name__ == "__main__":
    main()