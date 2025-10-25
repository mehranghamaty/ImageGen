#!/usr/bin/env python3
"""
Enhanced simple text-to-animation with better animation types
"""
import torch
import torch.nn as nn
from transformers import CLIPTextModel, CLIPTokenizer
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import argparse
import math

class EnhancedTextToAnimation(nn.Module):
    """Enhanced procedural animation generator"""
    
    def __init__(self, num_frames=8, height=512, width=512):
        super().__init__()
        self.num_frames = num_frames
        self.height = height
        self.width = width
        
        # Text encoder
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
        
        # Animation parameter networks
        self.text_dim = 512
        self.hidden_dim = 256
        
        # Different networks for different animation types
        self.motion_net = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 32),  # Motion parameters
        )
        
        self.style_net = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 16),  # Style parameters
        )
        
        # Initialize networks
        self._init_networks()
    
    def _init_networks(self):
        """Initialize networks with reasonable defaults"""
        with torch.no_grad():
            for net in [self.motion_net, self.style_net]:
                net[-1].weight.fill_(0.01)
                net[-1].bias.fill_(0.5)
    
    def encode_text(self, text):
        """Encode text to CLIP embeddings"""
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.text_encoder.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            return outputs.pooler_output
    
    def analyze_text(self, text):
        """Analyze text to determine animation type and extract key elements"""
        text_lower = text.lower()
        
        animation_type = "movement"  # default
        source_char = "○"
        target_char = "●"
        
        # Detect transformation
        if any(word in text_lower for word in ['turn', 'transform', 'change', 'become', 'into']):
            animation_type = "transformation"
            
            # Extract characters
            if 'c' in text_lower and 's' in text_lower:
                source_char = "C"
                target_char = "S"
            elif any(char in text_lower for char in ['letter', 'alphabet']):
                source_char = "A"
                target_char = "Z"
        
        # Detect other animation types
        elif any(word in text_lower for word in ['dance', 'dancing', 'move', 'bounce']):
            animation_type = "dance"
        elif any(word in text_lower for word in ['fade', 'disappear', 'appear']):
            animation_type = "fade"
        elif any(word in text_lower for word in ['rotate', 'spin', 'turn']):
            animation_type = "rotation"
        
        return {
            'type': animation_type,
            'source': source_char,
            'target': target_char,
            'text': text
        }
    
    def create_transformation_animation(self, motion_params, style_params, source_char, target_char):
        """Create character transformation animation"""
        frames = []
        
        # Extract parameters
        font_size = int(60 + motion_params[0] * 120)  # 60-180
        rotation_speed = motion_params[1] * 90  # 0-90 degrees per frame
        scale_variation = 0.8 + motion_params[2] * 0.6  # 0.8-1.4
        fade_style = style_params[0]  # 0-1
        
        print(f"🎨 Transform: {source_char} → {target_char} (font: {font_size}, rotation: {rotation_speed:.1f}°)")
        
        for frame_idx in range(self.num_frames):
            img = Image.new('RGB', (self.width, self.height), 'white')
            draw = ImageDraw.Draw(img)
            
            progress = frame_idx / (self.num_frames - 1)
            
            # Try to get a good font
            font = self._get_font(font_size)
            
            center_x, center_y = self.width // 2, self.height // 2
            
            # Smooth transition
            if progress < 0.3:
                # Show source character
                char = source_char
                alpha = 1.0
                scale = 1.0
                rotation = 0
            elif progress < 0.7:
                # Transition phase
                char = source_char if (frame_idx % 2 == 0) else target_char
                trans_progress = (progress - 0.3) / 0.4
                alpha = 0.7 + 0.3 * math.sin(trans_progress * math.pi * 4)
                scale = scale_variation * (1.0 + 0.3 * math.sin(trans_progress * math.pi * 2))
                rotation = trans_progress * rotation_speed
            else:
                # Show target character
                char = target_char
                alpha = 1.0
                scale = 1.0
                rotation = 0
            
            # Draw character with effects
            self._draw_character(draw, char, center_x, center_y, font, alpha, scale, rotation, style_params)
            
            frames.append(img)
        
        return frames
    
    def create_dance_animation(self, motion_params, style_params, char="♪"):
        """Create dancing animation"""
        frames = []
        
        amplitude = 50 + motion_params[0] * 100  # Movement amplitude
        frequency = 0.5 + motion_params[1] * 2.0  # Movement frequency
        font_size = int(80 + style_params[0] * 100)
        
        print(f"💃 Dance animation (amplitude: {amplitude:.1f}, freq: {frequency:.1f})")
        
        for frame_idx in range(self.num_frames):
            img = Image.new('RGB', (self.width, self.height), 'white')
            draw = ImageDraw.Draw(img)
            
            t = frame_idx / self.num_frames * 2 * math.pi * frequency
            
            # Dancing motion
            x_offset = amplitude * math.sin(t)
            y_offset = amplitude * 0.5 * math.cos(t * 2)
            rotation = 15 * math.sin(t * 1.5)
            scale = 0.9 + 0.2 * math.sin(t * 3)
            
            center_x = self.width // 2 + x_offset
            center_y = self.height // 2 + y_offset
            
            font = self._get_font(font_size)
            self._draw_character(draw, char, center_x, center_y, font, 1.0, scale, rotation, style_params)
            
            frames.append(img)
        
        return frames
    
    def create_movement_animation(self, motion_params, style_params, char="●"):
        """Create simple movement animation"""
        frames = []
        
        path_type = int(motion_params[0] * 3)  # 0=linear, 1=arc, 2=spiral
        speed = 0.5 + motion_params[1] * 1.0
        font_size = int(60 + style_params[0] * 80)
        
        print(f"🏃 Movement animation (path: {path_type}, speed: {speed:.1f})")
        
        for frame_idx in range(self.num_frames):
            img = Image.new('RGB', (self.width, self.height), 'white')
            draw = ImageDraw.Draw(img)
            
            progress = (frame_idx / self.num_frames) * speed
            progress = min(progress, 1.0)
            
            # Different movement paths
            if path_type == 0:  # Linear
                x = self.width * 0.1 + (self.width * 0.8) * progress
                y = self.height // 2
            elif path_type == 1:  # Arc
                angle = progress * math.pi
                x = self.width * 0.1 + (self.width * 0.8) * progress
                y = self.height // 2 - 100 * math.sin(angle)
            else:  # Spiral
                angle = progress * math.pi * 4
                radius = 100 * progress
                x = self.width // 2 + radius * math.cos(angle)
                y = self.height // 2 + radius * math.sin(angle)
            
            font = self._get_font(font_size)
            self._draw_character(draw, char, x, y, font, 1.0, 1.0, progress * 360, style_params)
            
            frames.append(img)
        
        return frames
    
    def _get_font(self, size):
        """Get the best available font"""
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", size)
        except:
            try:
                return ImageFont.truetype("/System/Library/Fonts/Arial.ttf", size)
            except:
                return ImageFont.load_default()
    
    def _draw_character(self, draw, char, x, y, font, alpha, scale, rotation, style_params):
        """Draw a character with various effects"""
        # Create temporary image for effects
        temp_size = 200
        temp_img = Image.new('RGBA', (temp_size, temp_size), (255, 255, 255, 0))
        temp_draw = ImageDraw.Draw(temp_img)
        
        # Color based on style
        gray_val = int(255 * (0.2 + 0.6 * style_params[1] if len(style_params) > 1 else 0.5))
        color = (gray_val, gray_val, gray_val, int(255 * alpha))
        
        # Draw character
        try:
            bbox = temp_draw.textbbox((0, 0), char, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            text_x = (temp_size - text_width) // 2
            text_y = (temp_size - text_height) // 2
            temp_draw.text((text_x, text_y), char, fill=color, font=font)
        except:
            # Fallback rectangle
            size = temp_size // 3
            rect_x = (temp_size - size) // 2
            rect_y = (temp_size - size) // 2
            temp_draw.rectangle([rect_x, rect_y, rect_x + size, rect_y + size], fill=color)
        
        # Apply rotation
        if rotation != 0:
            temp_img = temp_img.rotate(rotation, expand=False)
        
        # Apply scaling
        if scale != 1.0:
            new_size = int(temp_size * scale)
            temp_img = temp_img.resize((new_size, new_size), Image.LANCZOS)
            temp_size = new_size
        
        # Paste onto main image
        paste_x = int(x - temp_size // 2)
        paste_y = int(y - temp_size // 2)
        
        # Ensure paste coordinates are valid
        paste_x = max(0, min(paste_x, draw.im.size[0] - temp_size))
        paste_y = max(0, min(paste_y, draw.im.size[1] - temp_size))
        
        if temp_img.mode == 'RGBA':
            # Create a base image to paste onto
            base = Image.new('RGBA', draw.im.size, (255, 255, 255, 0))
            base.paste(temp_img, (paste_x, paste_y), temp_img)
            # Convert back to RGB and composite
            draw.im.paste(base, (0, 0), base)
    
    def generate(self, prompt):
        """Generate animation from text prompt"""
        print(f"🎬 Generating enhanced animation for: '{prompt}'")
        
        # Analyze text
        analysis = self.analyze_text(prompt)
        print(f"🔍 Detected: {analysis['type']} animation")
        
        # Encode text
        text_emb = self.encode_text(prompt)
        
        # Generate parameters
        with torch.no_grad():
            motion_params = torch.sigmoid(self.motion_net(text_emb)).cpu().numpy().flatten()
            style_params = torch.sigmoid(self.style_net(text_emb)).cpu().numpy().flatten()
        
        # Create appropriate animation
        if analysis['type'] == 'transformation':
            frames = self.create_transformation_animation(
                motion_params, style_params, 
                analysis['source'], analysis['target']
            )
        elif analysis['type'] == 'dance':
            frames = self.create_dance_animation(motion_params, style_params)
        else:
            frames = self.create_movement_animation(motion_params, style_params)
        
        return frames

def main():
    parser = argparse.ArgumentParser(description="Enhanced simple text-to-animation")
    parser.add_argument("--prompt", type=str, default="can you give me a generated clip of cs turning into ss")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--out", type=str, default="enhanced_animation.gif")
    
    args = parser.parse_args()
    
    os.makedirs("output", exist_ok=True)
    if not args.out.startswith("output/"):
        args.out = f"output/{args.out}"
    
    print("🎯 Enhanced Text-to-Animation Generator")
    print(f"📝 Prompt: '{args.prompt}'")
    print(f"📏 Size: {args.width}x{args.height}, {args.frames} frames")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Device: {device}")
    
    try:
        model = EnhancedTextToAnimation(
            num_frames=args.frames,
            height=args.height,
            width=args.width
        )
        model = model.to(device)
        print("✅ Enhanced model ready")
        
        frames = model.generate(args.prompt)
        
        if frames:
            print(f"💾 Saving {len(frames)} frames...")
            frames[0].save(
                args.out,
                save_all=True,
                append_images=frames[1:],
                duration=150,
                loop=0
            )
            
            file_size = os.path.getsize(args.out)
            print(f"✅ Enhanced animation saved: {args.out}")
            print(f"📊 File size: {file_size:,} bytes")
        else:
            print("❌ No frames generated")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()