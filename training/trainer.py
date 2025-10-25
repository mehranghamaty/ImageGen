import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import os
import json
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm
import wandb
from pathlib import Path

from ..models.text_to_animation import TextToAnimationModel

class VideoDataset(Dataset):
    """Dataset for text-video pairs."""
    
    def __init__(self, 
                 data_dir: str,
                 annotations_file: str,
                 num_frames: int = 16,
                 height: int = 64,
                 width: int = 64,
                 transform=None):
        
        self.data_dir = Path(data_dir)
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.transform = transform
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        item = self.annotations[idx]
        video_path = self.data_dir / item['video_file']
        text = item['text']
        
        # Load video
        video = self.load_video(video_path)
        
        # Convert to black and white
        video = self.to_grayscale(video)
        
        # Apply transforms
        if self.transform:
            video = self.transform(video)
        
        return {
            'video': video,
            'text': text
        }
    
    def load_video(self, video_path: Path) -> torch.Tensor:
        """Load video from file."""
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        
        while len(frames) < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                # Loop video if shorter than required frames
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret:
                    break
            
            # Resize frame
            frame = cv2.resize(frame, (self.width, self.height))
            frames.append(frame)
        
        cap.release()
        
        # Pad or truncate to exact number of frames
        while len(frames) < self.num_frames:
            frames.append(frames[-1])  # Repeat last frame
        frames = frames[:self.num_frames]
        
        # Convert to tensor (frames, height, width, channels)
        video = np.stack(frames, axis=0)
        video = torch.from_numpy(video).float() / 255.0
        
        # Rearrange to (channels, frames, height, width)
        video = video.permute(3, 0, 1, 2)
        
        return video
    
    def to_grayscale(self, video: torch.Tensor) -> torch.Tensor:
        """Convert video to grayscale."""
        if video.shape[0] == 3:  # RGB
            # Use luminance weights
            weights = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1, 1)
            video = torch.sum(video * weights, dim=0, keepdim=True)
        return video

class VideoTrainer:
    """Trainer for text-to-animation model."""
    
    def __init__(self,
                 model: TextToAnimationModel,
                 train_dataset: VideoDataset,
                 val_dataset: Optional[VideoDataset] = None,
                 batch_size: int = 2,
                 learning_rate: float = 1e-4,
                 num_epochs: int = 100,
                 device: str = 'cuda',
                 save_dir: str = 'checkpoints',
                 use_wandb: bool = False):
        
        self.model = model.to(device)
        self.device = device
        self.num_epochs = num_epochs
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Data loaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=4
        )
        
        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=4
            )
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=0.01
        )
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Tracking
        self.use_wandb = use_wandb
        if use_wandb:
            wandb.init(project="text-to-animation")
    
    def train_step(self, batch: Dict) -> float:
        """Single training step."""
        self.model.train()
        
        videos = batch['video'].to(self.device)
        texts = batch['text']
        
        # Encode text
        text_embeddings = self.model.encode_text(texts)
        
        # Add noise to videos (diffusion training)
        noise = torch.randn_like(videos)
        timesteps = torch.randint(
            0, 1000, (videos.shape[0],), device=self.device
        ).long()
        
        # Forward diffusion (add noise)
        noisy_videos = self.add_noise(videos, noise, timesteps)
        
        # Predict noise
        predicted_noise = self.model.video_unet(
            noisy_videos,
            timesteps,
            encoder_hidden_states=text_embeddings
        )
        
        # Compute loss
        loss = self.criterion(predicted_noise, noise)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def add_noise(self, videos: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Add noise to videos according to diffusion schedule."""
        # Simple linear noise schedule
        alpha = 1 - (timesteps.float() / 1000).view(-1, 1, 1, 1, 1)
        return alpha * videos + (1 - alpha) * noise
    
    def validate(self) -> float:
        """Validation step."""
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                videos = batch['video'].to(self.device)
                texts = batch['text']
                
                text_embeddings = self.model.encode_text(texts)
                noise = torch.randn_like(videos)
                timesteps = torch.randint(
                    0, 1000, (videos.shape[0],), device=self.device
                ).long()
                
                noisy_videos = self.add_noise(videos, noise, timesteps)
                predicted_noise = self.model.video_unet(
                    noisy_videos,
                    timesteps,
                    encoder_hidden_states=text_embeddings
                )
                
                loss = self.criterion(predicted_noise, noise)
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def train(self):
        """Full training loop."""
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            # Training
            train_loss = 0.0
            num_batches = 0
            
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
            for batch in pbar:
                loss = self.train_step(batch)
                train_loss += loss
                num_batches += 1
                
                pbar.set_postfix({'loss': f'{loss:.4f}'})
            
            train_loss /= num_batches
            
            # Validation
            val_loss = self.validate()
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Logging
            print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'learning_rate': self.scheduler.get_last_lr()[0]
                })
            
            # Save checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, train_loss, val_loss, is_best=True)
            
            # Regular checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch, train_loss, val_loss)
    
    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss
        }
        
        # Save regular checkpoint
        checkpoint_path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.save_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"Best model saved to {best_path}")

def create_sample_dataset(output_dir: str, num_samples: int = 100):
    """Create a sample dataset for testing."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Sample prompts
    prompts = [
        "A cat walking slowly",
        "Rain falling gently",
        "A tree swaying in the wind",
        "Clouds moving across the sky",
        "A bird flying",
        "Water flowing in a river",
        "A person walking",
        "Smoke rising up",
        "A ball bouncing",
        "Leaves falling from a tree"
    ]
    
    annotations = []
    
    for i in range(num_samples):
        # Create simple synthetic video
        video_name = f"video_{i:04d}.mp4"
        video_path = output_dir / video_name
        
        # Generate simple moving pattern
        frames = []
        for frame_idx in range(16):
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            
            # Create moving circle
            center_x = int(32 + 20 * np.sin(frame_idx * 0.5))
            center_y = int(32 + 20 * np.cos(frame_idx * 0.5))
            cv2.circle(frame, (center_x, center_y), 5, (255, 255, 255), -1)
            
            frames.append(frame)
        
        # Save video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, 8.0, (64, 64))
        for frame in frames:
            out.write(frame)
        out.release()
        
        # Add to annotations
        annotations.append({
            'video_file': video_name,
            'text': prompts[i % len(prompts)]
        })
    
    # Save annotations
    with open(output_dir / 'annotations.json', 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Sample dataset created in {output_dir}")

if __name__ == "__main__":
    # Create sample dataset
    create_sample_dataset("sample_data", num_samples=50)
    
    # Initialize dataset and model
    dataset = VideoDataset("sample_data", "sample_data/annotations.json")
    model = TextToAnimationModel()
    
    # Train
    trainer = VideoTrainer(model, dataset)
    trainer.train()