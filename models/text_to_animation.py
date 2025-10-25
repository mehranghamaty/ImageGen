import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import UNet2DConditionModel, DDPMScheduler, DDIMScheduler, AutoencoderKL
import numpy as np
from typing import List, Optional, Union
import cv2
from PIL import Image
import imageio

class TextEncoder(nn.Module):
    """Text encoder using CLIP for text-to-feature conversion."""
    
    def __init__(self, model_name: str = "runwayml/stable-diffusion-v1-5"):
        super().__init__()
        # Use the same text encoder as Stable Diffusion for compatibility
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
        self.text_model = CLIPTextModel.from_pretrained(model_name, subfolder="text_encoder")
        self.hidden_size = self.text_model.config.hidden_size
        
    def forward(self, text: Union[str, List[str]]) -> torch.Tensor:
        """Encode text to embeddings."""
        device = next(self.parameters()).device
        
        # Ensure text is a list for consistent processing
        if isinstance(text, str):
            text = [text]
            
        tokens = self.tokenizer(
            text, 
            padding=True, 
            truncation=True, 
            return_tensors="pt",
            max_length=77
        )
        
        # Move tokens to the correct device
        tokens = {k: v.to(device) for k, v in tokens.items()}
        
        with torch.no_grad():
            text_features = self.text_model(**tokens).last_hidden_state
        
        return text_features

class TemporalAttention(nn.Module):
    """Temporal attention module for video generation."""
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, frames, height, width, dim)
        """
        b, f, h, w, d = x.shape
        x = x.view(b * h * w, f, d)
        
        residual = x
        x = self.norm(x)
        
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(b * h * w, f, self.num_heads, self.head_dim).transpose(1, 2), qkv)
        
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).contiguous().view(b * h * w, f, d)
        out = self.proj(out)
        out = out + residual
        
        return out.view(b, f, h, w, d)

class VideoUNet(nn.Module):
    """3D UNet for video generation with temporal attention."""
    
    def __init__(self, 
                 in_channels: int = 4,
                 out_channels: int = 4,
                 cross_attention_dim: int = 768,
                 num_frames: int = 16):
        super().__init__()
        
        self.num_frames = num_frames
        
        # Use a pre-trained 2D UNet as base
        self.unet_2d = UNet2DConditionModel.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            subfolder="unet",
            in_channels=in_channels,
            cross_attention_dim=cross_attention_dim
        )
        
        # Add temporal layers
        self.temporal_attention_layers = nn.ModuleList([
            TemporalAttention(320),  # For different resolution levels
            TemporalAttention(640),
            TemporalAttention(1280),
            TemporalAttention(1280),
        ])
        
        # Modify output for single channel (black and white)
        self.final_conv = nn.Conv2d(out_channels, 1, kernel_size=1)
        
    def forward(self, 
                sample: torch.Tensor,
                timestep: torch.Tensor,
                encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        """
        sample: (batch, channels, frames, height, width)
        encoder_hidden_states: (batch, seq_len, hidden_dim)
        """
        batch_size, channels, frames, height, width = sample.shape
        
        # Reshape for 2D processing
        sample = sample.permute(0, 2, 1, 3, 4).contiguous()  # (batch, frames, channels, height, width)
        sample = sample.view(batch_size * frames, channels, height, width)
        
        # Handle text embeddings properly for classifier-free guidance
        # encoder_hidden_states shape: (batch*2, seq_len, hidden_dim) due to CFG
        emb_batch_size = encoder_hidden_states.shape[0]
        seq_len, hidden_dim = encoder_hidden_states.shape[1], encoder_hidden_states.shape[2]
        
        # Repeat text embeddings for each frame
        # Each batch item needs to be repeated for all frames
        encoder_hidden_states = encoder_hidden_states.unsqueeze(1).repeat(1, frames, 1, 1)  # (batch*2, frames, seq_len, hidden_dim)
        encoder_hidden_states = encoder_hidden_states.view(emb_batch_size * frames, seq_len, hidden_dim)
        
        # Handle timestep properly
        if timestep.dim() == 0:  # scalar timestep
            timestep = timestep.expand(batch_size * frames)
        else:  # batch of timesteps
            timestep = timestep.repeat_interleave(frames)
        
        # Process through 2D UNet
        output = self.unet_2d(sample, timestep, encoder_hidden_states).sample
        
        # Reshape back to video format
        output = output.view(batch_size, frames, -1, height, width)
        output = output.permute(0, 2, 1, 3, 4).contiguous()  # (batch, channels, frames, height, width)
        
        # Convert to black and white
        batch_out, channels_out, frames_out = output.shape[0], output.shape[1], output.shape[2]
        height_out, width_out = output.shape[3], output.shape[4]
        
        # Reshape to process through conv layer
        output_flat = output.view(batch_out * frames_out, channels_out, height_out, width_out)
        output_flat = self.final_conv(output_flat)  # Conv2d expects (N, C, H, W)
        
        # Reshape back to video format: (batch, 1, frames, height, width)  
        output = output_flat.view(batch_out, 1, frames_out, height_out, width_out)
        
        return output

class TextToAnimationModel(nn.Module):
    """Complete text-to-animation model."""
    
    def __init__(self,
                 num_frames: int = 16,
                 height: int = 64,
                 width: int = 64,
                 num_inference_steps: int = 50):
        super().__init__()
        
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.num_inference_steps = num_inference_steps
        
        # Initialize components
        self.text_encoder = TextEncoder()
        self.video_unet = VideoUNet(num_frames=num_frames)
        self.scheduler = DDIMScheduler.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="scheduler")
        
        # Use the actual VAE from Stable Diffusion for proper decoding
        self.vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae")
        
        # VAE scale factor
        self.register_buffer("latent_scale", torch.tensor(0.18215))
        
    def encode_text(self, prompt: Union[str, List[str]]) -> torch.Tensor:
        """Encode text prompt to embeddings."""
        return self.text_encoder(prompt)
    
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents to video frames using the VAE with memory optimization."""
        # Scale latents
        latents = latents / self.latent_scale
        
        # Handle video latents by processing frame by frame to save memory
        batch_size, channels, num_frames, height, width = latents.shape
        
        decoded_frames = []
        
        with torch.no_grad():
            for frame_idx in range(num_frames):
                # Process one frame at a time
                frame_latents = latents[:, :, frame_idx, :, :]  # (batch, channels, height, width)
                
                # Decode using VAE
                try:
                    decoded_frame = self.vae.decode(frame_latents).sample
                    
                    # Convert RGB to grayscale for black and white animation
                    if decoded_frame.shape[1] == 3:  # RGB
                        # Use luminance weights for better grayscale conversion
                        grayscale = 0.299 * decoded_frame[:, 0:1] + 0.587 * decoded_frame[:, 1:2] + 0.114 * decoded_frame[:, 2:3]
                        decoded_frame = grayscale
                    
                    decoded_frames.append(decoded_frame)
                    
                except torch.cuda.OutOfMemoryError:
                    print("⚠️ VAE decode failed due to memory, falling back to simple decode")
                    # Fallback to simple decoding
                    simple_frame = torch.tanh(frame_latents)
                    if simple_frame.shape[1] > 1:
                        simple_frame = simple_frame.mean(dim=1, keepdim=True)
                    decoded_frames.append(simple_frame)
                
                # Clear cache to free memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Stack frames back into video format: (batch, channels, frames, height, width)
        if decoded_frames:
            decoded = torch.stack([f.squeeze(2) if f.dim() == 5 else f for f in decoded_frames], dim=2)
        else:
            # Complete fallback
            print("⚠️ Using complete fallback decoding")
            decoded = torch.tanh(latents)
            if decoded.shape[1] > 1:
                decoded = decoded.mean(dim=1, keepdim=True)
        
        return decoded
    
    @torch.no_grad()
    def generate(self, 
                 prompt: Union[str, List[str]],
                 num_frames: Optional[int] = None,
                 guidance_scale: float = 7.5,
                 generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Generate animation from text prompt."""
        
        device = next(self.parameters()).device
        num_frames = num_frames or self.num_frames
        
        if isinstance(prompt, str):
            batch_size = 1
            prompts = [prompt]
        else:
            batch_size = len(prompt)
            prompts = prompt
        
        # Process both conditional and unconditional text together to ensure consistent padding
        unconditional_prompts = [""] * batch_size
        all_prompts = unconditional_prompts + prompts
        
        # Encode all texts together for consistent sequence length
        all_embeddings = self.encode_text(all_prompts)
        
        # Split back into unconditional and conditional embeddings
        uncond_embeddings = all_embeddings[:batch_size]
        text_embeddings = all_embeddings[batch_size:]
        
        # Concatenate for classifier-free guidance: [uncond, cond]
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings], dim=0)
        
        # Initialize random latents at higher resolution
        # Use minimum 64x64 latent space for better quality
        latent_height = max(64, self.height // 8)
        latent_width = max(64, self.width // 8)
        
        latents = torch.randn(
            (batch_size, 4, num_frames, latent_height, latent_width),
            generator=generator,
            device=device
        )
        
        # Set timesteps
        self.scheduler.set_timesteps(self.num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        
        # Denoising loop
        for i, t in enumerate(timesteps):
            # Expand latents for classifier-free guidance
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # Predict noise
            noise_pred = self.video_unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            )
            
            # Classifier-free guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            
            # Update latents
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample
        
        # Decode latents to video
        video = self.decode_latents(latents)
        return video
    
    def save_animation(self, 
                      video: torch.Tensor,
                      output_path: str,
                      fps: int = 8) -> None:
        """Save video tensor as animation file."""
        
        # Handle different tensor shapes
        if video.dim() == 5:  # (batch, channels, frames, height, width)
            video = video[0]  # Remove batch dimension -> (channels, frames, height, width)
            
        if video.dim() == 4:  # (channels, frames, height, width)
            # Take the first channel for grayscale or average all channels
            if video.shape[0] == 1:
                video = video[0]  # (frames, height, width)
            else:
                video = video.mean(dim=0)  # Average channels -> (frames, height, width)
        
        # Convert to numpy and scale to [0, 255]
        video = (video + 1) / 2  # Scale from [-1, 1] to [0, 1]
        video = (video * 255).clamp(0, 255).byte().cpu().numpy()
        
        # Create list of PIL Images
        frames = []
        for frame in video:
            # Ensure frame is 2D (height, width)
            if frame.ndim == 3:
                frame = frame.squeeze()  # Remove singleton dimensions
            
            # Convert to 3-channel RGB for better compatibility
            if frame.ndim == 2:  # Grayscale (height, width)
                frame_3ch = np.stack([frame, frame, frame], axis=-1)  # (height, width, 3)
            else:
                raise ValueError(f"Unexpected frame shape: {frame.shape}")
            
            frames.append(Image.fromarray(frame_3ch))
        
        # Save as GIF
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=1000//fps,
            loop=0
        )
        
        print(f"Animation saved to {output_path}")

def create_model(num_frames: int = 16, 
                height: int = 256, 
                width: int = 256) -> TextToAnimationModel:
    """Factory function to create the model."""
    return TextToAnimationModel(
        num_frames=num_frames,
        height=height,
        width=width
    )