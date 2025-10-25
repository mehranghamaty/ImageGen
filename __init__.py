# Text-to-Animation Model Package

from .models.text_to_animation import TextToAnimationModel, create_model
from .utils.video_utils import (
    video_to_frames, 
    frames_to_video, 
    frames_to_gif,
    tensor_to_video,
    create_simple_animation
)
from .training.trainer import VideoTrainer, VideoDataset

__version__ = "0.1.0"
__author__ = "AI Assistant"
__description__ = "Deep learning model for generating black and white animations from text"

__all__ = [
    "TextToAnimationModel",
    "create_model",
    "VideoTrainer",
    "VideoDataset",
    "video_to_frames",
    "frames_to_video", 
    "frames_to_gif",
    "tensor_to_video",
    "create_simple_animation"
]