import numpy as np
import cv2
from PIL import Image
import torch
import os
from typing import List, Tuple, Union
import imageio
from pathlib import Path

def video_to_frames(video_path: str, max_frames: int = None) -> List[np.ndarray]:
    """Convert video file to list of frames."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frames.append(frame)
        frame_count += 1
        
        if max_frames and frame_count >= max_frames:
            break
    
    cap.release()
    return frames

def frames_to_video(frames: List[np.ndarray], 
                   output_path: str, 
                   fps: int = 8,
                   codec: str = 'mp4v') -> None:
    """Save list of frames as video file."""
    if not frames:
        return
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*codec)
    
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        out.write(frame)
    
    out.release()

def frames_to_gif(frames: List[np.ndarray], 
                 output_path: str, 
                 fps: int = 8,
                 loop: int = 0) -> None:
    """Save list of frames as GIF."""
    pil_frames = []
    for frame in frames:
        # Convert BGR to RGB
        if len(frame.shape) == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame
        pil_frames.append(Image.fromarray(frame_rgb))
    
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=1000//fps,
        loop=loop
    )

def resize_frames(frames: List[np.ndarray], 
                 size: Tuple[int, int]) -> List[np.ndarray]:
    """Resize all frames to specified size."""
    resized_frames = []
    for frame in frames:
        resized = cv2.resize(frame, size)
        resized_frames.append(resized)
    return resized_frames

def to_grayscale(frames: List[np.ndarray]) -> List[np.ndarray]:
    """Convert frames to grayscale."""
    gray_frames = []
    for frame in frames:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        gray_frames.append(gray)
    return gray_frames

def normalize_frames(frames: List[np.ndarray], 
                    to_range: Tuple[float, float] = (-1.0, 1.0)) -> List[np.ndarray]:
    """Normalize frames to specified range."""
    normalized_frames = []
    min_val, max_val = to_range
    
    for frame in frames:
        frame_float = frame.astype(np.float32) / 255.0
        frame_normalized = frame_float * (max_val - min_val) + min_val
        normalized_frames.append(frame_normalized)
    
    return normalized_frames

def denormalize_frames(frames: List[np.ndarray], 
                      from_range: Tuple[float, float] = (-1.0, 1.0)) -> List[np.ndarray]:
    """Denormalize frames from specified range to [0, 255]."""
    denormalized_frames = []
    min_val, max_val = from_range
    
    for frame in frames:
        frame_denorm = (frame - min_val) / (max_val - min_val)
        frame_uint8 = (frame_denorm * 255).astype(np.uint8)
        denormalized_frames.append(frame_uint8)
    
    return denormalized_frames

def tensor_to_video(tensor: torch.Tensor, 
                   output_path: str,
                   fps: int = 8,
                   denormalize: bool = True) -> None:
    """Convert video tensor to video file."""
    # Convert tensor to numpy
    if tensor.dim() == 5:  # (batch, channels, frames, height, width)
        tensor = tensor.squeeze(0)  # Remove batch dimension
    
    if tensor.dim() == 4:  # (channels, frames, height, width)
        tensor = tensor.permute(1, 2, 3, 0)  # (frames, height, width, channels)
    
    video_np = tensor.detach().cpu().numpy()
    
    # Denormalize if needed
    if denormalize:
        video_np = (video_np + 1) / 2  # From [-1, 1] to [0, 1]
        video_np = (video_np * 255).astype(np.uint8)
    
    # Convert to list of frames
    frames = []
    for i in range(video_np.shape[0]):
        frame = video_np[i]
        if frame.shape[-1] == 1:  # Grayscale
            frame = np.repeat(frame, 3, axis=-1)  # Convert to 3-channel
        frames.append(frame)
    
    # Save as video or GIF based on extension
    if output_path.endswith('.gif'):
        frames_to_gif(frames, output_path, fps)
    else:
        # Convert RGB back to BGR for OpenCV
        bgr_frames = [cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) for frame in frames]
        frames_to_video(bgr_frames, output_path, fps)

def create_simple_animation(width: int = 64, 
                          height: int = 64, 
                          num_frames: int = 16,
                          animation_type: str = "circle") -> List[np.ndarray]:
    """Create simple synthetic animation for testing."""
    frames = []
    
    for i in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        if animation_type == "circle":
            # Moving circle
            center_x = int(width/2 + (width/4) * np.sin(i * 2 * np.pi / num_frames))
            center_y = int(height/2 + (height/4) * np.cos(i * 2 * np.pi / num_frames))
            cv2.circle(frame, (center_x, center_y), 5, (255, 255, 255), -1)
            
        elif animation_type == "square":
            # Moving square
            size = 10
            center_x = int(width/2 + (width/4) * np.sin(i * 2 * np.pi / num_frames))
            center_y = int(height/2 + (height/4) * np.cos(i * 2 * np.pi / num_frames))
            top_left = (center_x - size//2, center_y - size//2)
            bottom_right = (center_x + size//2, center_y + size//2)
            cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), -1)
            
        elif animation_type == "line":
            # Rotating line
            center = (width//2, height//2)
            angle = i * 2 * np.pi / num_frames
            end_x = int(center[0] + 20 * np.cos(angle))
            end_y = int(center[1] + 20 * np.sin(angle))
            cv2.line(frame, center, (end_x, end_y), (255, 255, 255), 2)
        
        frames.append(frame)
    
    return frames

def interpolate_frames(frames: List[np.ndarray], 
                      target_length: int) -> List[np.ndarray]:
    """Interpolate frames to achieve target length."""
    if len(frames) == target_length:
        return frames
    
    if len(frames) > target_length:
        # Downsample
        indices = np.linspace(0, len(frames) - 1, target_length, dtype=int)
        return [frames[i] for i in indices]
    else:
        # Upsample with linear interpolation
        indices = np.linspace(0, len(frames) - 1, target_length)
        interpolated = []
        
        for idx in indices:
            lower_idx = int(np.floor(idx))
            upper_idx = int(np.ceil(idx))
            
            if lower_idx == upper_idx:
                interpolated.append(frames[lower_idx])
            else:
                # Linear interpolation
                alpha = idx - lower_idx
                frame1 = frames[lower_idx].astype(np.float32)
                frame2 = frames[upper_idx].astype(np.float32)
                interpolated_frame = ((1 - alpha) * frame1 + alpha * frame2).astype(np.uint8)
                interpolated.append(interpolated_frame)
        
        return interpolated

def calculate_optical_flow(frames: List[np.ndarray]) -> List[np.ndarray]:
    """Calculate optical flow between consecutive frames."""
    if len(frames) < 2:
        return []
    
    flows = []
    
    for i in range(len(frames) - 1):
        frame1 = frames[i]
        frame2 = frames[i + 1]
        
        # Convert to grayscale if needed
        if len(frame1.shape) == 3:
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        else:
            gray1, gray2 = frame1, frame2
        
        # Calculate optical flow
        flow = cv2.calcOpticalFlowPyrLK(gray1, gray2, None, None)
        flows.append(flow)
    
    return flows

def add_noise_to_frames(frames: List[np.ndarray], 
                       noise_level: float = 0.1) -> List[np.ndarray]:
    """Add random noise to frames."""
    noisy_frames = []
    
    for frame in frames:
        noise = np.random.normal(0, noise_level * 255, frame.shape).astype(np.float32)
        noisy_frame = frame.astype(np.float32) + noise
        noisy_frame = np.clip(noisy_frame, 0, 255).astype(np.uint8)
        noisy_frames.append(noisy_frame)
    
    return noisy_frames

def create_dataset_sample():
    """Create sample data for testing the model."""
    # Create output directory
    sample_dir = Path("sample_data")
    sample_dir.mkdir(exist_ok=True)
    
    # Sample prompts and corresponding animation types
    samples = [
        ("A circle moving in a circular path", "circle"),
        ("A square moving around", "square"),
        ("A line rotating slowly", "line"),
        ("A white dot bouncing", "circle"),
        ("Simple geometric animation", "square")
    ]
    
    annotations = []
    
    for i, (prompt, anim_type) in enumerate(samples):
        # Create animation
        frames = create_simple_animation(
            width=64, 
            height=64, 
            num_frames=16, 
            animation_type=anim_type
        )
        
        # Convert to grayscale
        gray_frames = to_grayscale(frames)
        
        # Save as video
        video_name = f"sample_{i:03d}.mp4"
        video_path = sample_dir / video_name
        
        # Convert grayscale to 3-channel for video saving
        color_frames = [cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) for frame in gray_frames]
        frames_to_video(color_frames, str(video_path), fps=8)
        
        # Add to annotations
        annotations.append({
            "video_file": video_name,
            "text": prompt
        })
        
        print(f"Created sample {i+1}: {prompt}")
    
    # Save annotations
    import json
    with open(sample_dir / "annotations.json", "w") as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Sample dataset created in {sample_dir}")
    return str(sample_dir)

if __name__ == "__main__":
    # Test utilities
    print("Creating sample dataset...")
    sample_dir = create_dataset_sample()
    print(f"Sample dataset created in: {sample_dir}")