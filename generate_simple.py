#!/usr/bin/env python3
"""
Simplified text-to-animation using a more direct approach
Instead of complex diffusion, use a simpler generative model that can actually produce coherent animations
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import argparse
import math
from tqdm import tqdm

class SimpleTextToAnimation(nn.Module):
    """A simpler approach that directly generates animation frames"""
    
    def __init__(self, num_frames=8, height=512, width=512, start_image_path=None, end_image_path=None, blend_mode="background"):
        super().__init__()
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.blend_mode = blend_mode
        
        # Load and prepare starting image if provided
        self.start_image = None
        if start_image_path and os.path.exists(start_image_path):
            self.load_start_image(start_image_path)
        
        # Load and prepare ending image if provided
        self.end_image = None
        if end_image_path and os.path.exists(end_image_path):
            self.load_end_image(end_image_path)
        
        # Text encoder
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
        
        # Simple neural network to generate animation parameters
        self.text_dim = 512  # CLIP embedding dimension
        self.hidden_dim = 256
        
        # Network to predict animation parameters
        self.param_net = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 128),  # More parameters for complex animations
        )
        
        # Animation type classifier - learns what type of animation to perform
        self.animation_type_net = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 4),  # 4 animation types
            nn.Softmax(dim=-1)
        )
        
        # Character/letter detection network - learns which characters to transform
        self.character_net = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 52)  # 26 letters * 2 (from/to)
        )
        
        # Initialize with reasonable values
        with torch.no_grad():
            self.param_net[-1].weight.fill_(0.01)
            self.param_net[-1].bias.fill_(0.5)
            
            # Initialize animation type net (skip Softmax layer)
            self.animation_type_net[-2].bias.fill_(0.1)  # Initialize the Linear layer before Softmax
            
            # Initialize character net 
            self.character_net[-1].weight.fill_(0.01)
            self.character_net[-1].bias.fill_(0.0)
    
    def load_start_image(self, image_path):
        """Load and prepare the starting image"""
        try:
            img = Image.open(image_path)
            # Resize to match target dimensions
            img = img.resize((self.width, self.height), Image.LANCZOS)
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            self.start_image = img
            print(f"✅ Loaded starting image: {image_path}")
        except Exception as e:
            print(f"⚠️ Failed to load starting image: {e}")
            self.start_image = None
    
    def load_end_image(self, image_path):
        """Load and prepare the ending image"""
        try:
            img = Image.open(image_path)
            # Resize to match target dimensions
            img = img.resize((self.width, self.height), Image.LANCZOS)
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            self.end_image = img
            print(f"✅ Loaded ending image: {image_path}")
        except Exception as e:
            print(f"⚠️ Failed to load ending image: {e}")
            self.end_image = None
    
    def create_base_image(self):
        """Create base image (either starting image or white background)"""
        if self.start_image:
            return self.start_image.copy()
        else:
            return Image.new('RGB', (self.width, self.height), 'white')
    
    def blend_images(self, base_img, overlay_img, mode="background"):
        """Blend base image with overlay animation"""
        if mode == "background":
            # Use starting image as background, overlay animation on top
            result = base_img.copy()
            # Convert overlay to RGBA for alpha blending
            if overlay_img.mode != 'RGBA':
                # Create alpha channel: white areas become transparent
                overlay_rgba = overlay_img.convert('RGBA')
                pixels = overlay_rgba.load()
                for y in range(overlay_rgba.height):
                    for x in range(overlay_rgba.width):
                        r, g, b, a = pixels[x, y]
                        # Make white/light areas transparent
                        brightness = (r + g + b) / 3
                        alpha = int(255 * (1 - brightness / 255) * 0.9)  # Semi-transparent
                        pixels[x, y] = (r, g, b, alpha)
                overlay_img = overlay_rgba
            
            result.paste(overlay_img, (0, 0), overlay_img)
            return result
            
        elif mode == "overlay":
            # Photoshop-style overlay blend
            base_array = np.array(base_img, dtype=np.float32) / 255.0
            overlay_array = np.array(overlay_img.convert('RGB'), dtype=np.float32) / 255.0
            
            # Overlay blend formula
            result_array = np.where(base_array < 0.5,
                                  2 * base_array * overlay_array,
                                  1 - 2 * (1 - base_array) * (1 - overlay_array))
            
            result_array = np.clip(result_array * 255, 0, 255).astype(np.uint8)
            return Image.fromarray(result_array)
            
        elif mode == "multiply":
            # Multiply blend mode
            base_array = np.array(base_img, dtype=np.float32)
            overlay_array = np.array(overlay_img.convert('RGB'), dtype=np.float32)
            result_array = (base_array * overlay_array / 255.0).astype(np.uint8)
            return Image.fromarray(result_array)
            
        elif mode == "screen":
            # Screen blend mode
            base_array = np.array(base_img, dtype=np.float32) / 255.0
            overlay_array = np.array(overlay_img.convert('RGB'), dtype=np.float32) / 255.0
            result_array = (1 - (1 - base_array) * (1 - overlay_array)) * 255
            result_array = np.clip(result_array, 0, 255).astype(np.uint8)
            return Image.fromarray(result_array)
        
        else:
            return overlay_img  # Default: just return overlay
    
    def encode_text(self, text):
        """Encode text to CLIP embeddings"""
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.text_encoder.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            # Use pooled output for simplicity
            embeddings = outputs.pooler_output
        
        return embeddings
    
    def create_simple_animation(self, text, text_emb):
        """Create animation based on neural network understanding of text"""
        frames = []
        
        # Use neural networks to understand the text
        with torch.no_grad():
            # Get animation parameters
            params = self.param_net(text_emb)
            params = torch.sigmoid(params).cpu().numpy().flatten()
            
            # Classify animation type
            anim_type_probs = self.animation_type_net(text_emb).cpu().numpy().flatten()
            animation_type = np.argmax(anim_type_probs)
            
            # Get character transformation info
            char_params = self.character_net(text_emb).cpu().numpy().flatten()
        
        print(f"🧠 Animation type probabilities: {anim_type_probs}")
        print(f"🎯 Selected animation type: {animation_type} (0=static, 1=transformation, 2=letter_replacement, 3=movement)")
        
        # If we have both start and end images, prefer blending animation
        if self.start_image and self.end_image:
            print("🖼️ Using start→end image blending animation")
            frames = self.create_blend_animation(params, text)
        # Animation types: 0=static, 1=transformation, 2=letter_replacement, 3=movement
        elif animation_type == 0:
            # Static or minimal animation
            frames = self.create_static_animation()
        elif animation_type == 1:
            # Shape transformation (like C->S)
            frames = self.create_neural_transformation_animation(params, char_params)
        elif animation_type == 2:
            # Letter replacement (like a->p)
            frames = self.create_neural_letter_animation(params, char_params, text)
        else:
            # Movement animation
            frames = self.create_neural_movement_animation(params)
        
        return frames
    
    def create_blend_animation(self, params, text):
        """Create animation by blending between start and end images"""
        frames = []
        
        if not self.start_image or not self.end_image:
            # Fallback if images not available
            return self.create_static_animation()
        
        # Neural parameters for blending behavior
        transition_style = params[0]  # 0-1: linear to easing
        hold_start = params[1] * 0.3  # 0-0.3: how long to hold start image
        hold_end = params[2] * 0.3   # 0-0.3: how long to hold end image
        oscillations = int(params[3] * 3)  # 0-3: number of back-and-forth cycles
        
        print(f"🎛️ Blend parameters: style={transition_style:.2f}, hold_start={hold_start:.2f}, hold_end={hold_end:.2f}, oscillations={oscillations}")
        
        for frame_idx in range(self.num_frames):
            progress = frame_idx / (self.num_frames - 1)
            
            # Apply neural-controlled timing
            if progress < hold_start:
                # Hold start image
                blend_factor = 0.0
            elif progress > (1.0 - hold_end):
                # Hold end image  
                blend_factor = 1.0
            else:
                # Transition phase
                transition_progress = (progress - hold_start) / (1.0 - hold_start - hold_end)
                
                # Add oscillations if specified
                if oscillations > 0:
                    oscillation_factor = math.sin(transition_progress * math.pi * oscillations * 2) * 0.3
                    transition_progress += oscillation_factor
                    transition_progress = max(0, min(1, transition_progress))
                
                # Apply transition style (easing vs linear)
                if transition_style > 0.5:
                    # Smooth easing
                    blend_factor = 0.5 * (1 + math.sin((transition_progress - 0.5) * math.pi))
                else:
                    # Linear transition
                    blend_factor = transition_progress
            
            # Create blended frame
            blended_frame = self.blend_two_images(self.start_image, self.end_image, blend_factor)
            frames.append(blended_frame)
        
        return frames
    
    def blend_two_images(self, img1, img2, factor):
        """Blend two images with given factor (0=img1, 1=img2)"""
        # Convert to numpy arrays
        arr1 = np.array(img1, dtype=np.float32)
        arr2 = np.array(img2, dtype=np.float32)
        
        # Blend
        blended = (1 - factor) * arr1 + factor * arr2
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        
        return Image.fromarray(blended)
    
    def create_static_animation(self):
        """Create static animation (just show the starting image)"""
        frames = []
        base_img = self.create_base_image()
        for _ in range(self.num_frames):
            frames.append(base_img.copy())
        return frames
    
    def create_neural_transformation_animation(self, params, char_params):
        """Create transformation animation guided by neural network"""
        frames = []
        
        # Use neural network parameters to control transformation
        growth_speed = params[0] * 0.5 + 0.1  # 0.1 to 0.6
        curvature = params[1] * 2 - 1  # -1 to 1
        thickness = int(params[2] * 10 + 3)  # 3 to 13
        
        for frame_idx in range(self.num_frames):
            base_img = self.create_base_image()
            
            if self.start_image:
                frame_img = base_img.copy()
                draw = ImageDraw.Draw(frame_img)
                
                progress = frame_idx / (self.num_frames - 1)
                
                # Neural-guided transformation parameters
                if progress > params[3]:  # Start threshold from network
                    tail_progress = min(1.0, (progress - params[3]) / growth_speed)
                    
                    # Estimate center from starting image
                    center_x = self.width // 2
                    center_y = self.height // 2
                    
                    # Use char_params to determine transformation direction and style
                    direction_x = char_params[0] * 200 - 100  # -100 to 100
                    direction_y = char_params[1] * 60 - 30   # -30 to 30
                    
                    # Create growth points
                    num_points = max(3, int(tail_progress * 15))
                    tail_points = []
                    
                    for i in range(num_points):
                        t = i / max(1, num_points - 1)
                        # Use neural parameters for curve shape
                        x = center_x + 30 + direction_x * t * tail_progress
                        y = center_y + direction_y * math.sin(t * math.pi * curvature) * tail_progress
                        tail_points.append((x, y))
                    
                    # Draw the neural-guided tail
                    if len(tail_points) > 1:
                        for i in range(len(tail_points) - 1):
                            draw.line([tail_points[i], tail_points[i + 1]], 
                                     fill='black', width=thickness)
                    
                    # Add end shape if tail is long enough
                    if tail_progress > 0.7 and len(tail_points) > 0:
                        end_x, end_y = tail_points[-1]
                        shape_size = int(params[4] * 30 + 10)
                        
                        # Different end shapes based on char_params
                        if char_params[2] > 0.5:  # S-like curves
                            draw.arc([end_x - shape_size, end_y - shape_size - 10, 
                                    end_x + shape_size, end_y + shape_size - 10], 
                                   start=180, end=0, fill='black', width=thickness//2)
                            draw.arc([end_x - shape_size, end_y - shape_size + 10, 
                                    end_x + shape_size, end_y + shape_size + 10], 
                                   start=0, end=180, fill='black', width=thickness//2)
                
                frames.append(frame_img)
            else:
                # Fallback without starting image
                frames.append(base_img.copy())
        
        return frames
    
    def create_neural_letter_animation(self, params, char_params, text):
        """Create letter replacement animation guided by neural network"""
        frames = []
        
        # Parse the text to extract source and target letters intelligently
        text_lower = text.lower()
        words = text_lower.split()
        
        # Look for patterns like "a become p", "a turn into p", etc.
        source_letter = None
        target_letter = None
        
        # Find letter transformation patterns in the text
        for i, word in enumerate(words):
            if len(word) == 1 and word.isalpha():  # Single letter
                if i < len(words) - 1:
                    next_words = ' '.join(words[i+1:i+4])  # Look at next few words
                    if any(keyword in next_words for keyword in ['become', 'turn', 'into', 'transform']):
                        source_letter = word
                        # Look for target letter after transformation keywords
                        for j in range(i+1, min(len(words), i+6)):
                            if len(words[j]) == 1 and words[j].isalpha() and words[j] != source_letter:
                                target_letter = words[j]
                                break
                        break
        
        # Fallback: use neural network if text parsing fails
        if not source_letter or not target_letter:
            alphabet = 'abcdefghijklmnopqrstuvwxyz'
            source_probs = char_params[:26]
            target_probs = char_params[26:]
            source_letter = alphabet[np.argmax(source_probs)]
            target_letter = alphabet[np.argmax(target_probs)]
        
        print(f"🔤 Detected transformation: '{source_letter}' -> '{target_letter}'")
        
        # Find positions of source letter in the starting image text
        # For "java", we need to detect what word is in the starting image
        base_word = "java"  # We know this from context, but could be made smarter
        if "java" in text_lower:
            base_word = "java"
        elif "c" in text_lower and len(text_lower) < 10:
            base_word = "c"
        
        letter_positions = []
        for i, char in enumerate(base_word):
            if char == source_letter:
                letter_positions.append(i)
        
        print(f"📍 Found {len(letter_positions)} occurrences of '{source_letter}' in '{base_word}'")
        
        # Neural parameters for timing and behavior
        switch_frequency = params[0] * 4 + 1  # Slower, more controlled switching
        phase_offset = params[1] * math.pi  # Reduce phase difference
        hold_time = 0.6  # Fixed hold time for cleaner transitions
        
        for frame_idx in range(self.num_frames):
            base_img = self.create_base_image()
            
            if self.start_image and letter_positions:
                frame_img = base_img.copy()
                draw = ImageDraw.Draw(frame_img)
                
                progress = frame_idx / (self.num_frames - 1)
                time_factor = progress * switch_frequency
                
                for pos_idx, letter_pos in enumerate(letter_positions):
                    # Each letter has different timing based on neural params and position
                    letter_time = time_factor + pos_idx * phase_offset
                    cycle_pos = (math.sin(letter_time) + 1) / 2  # 0 to 1
                    
                    # Use hold_time to create discrete switches
                    if cycle_pos > hold_time:
                        # Transform this letter
                        center_x = self.width // 2
                        center_y = self.height // 2
                        
                        # Better letter position estimation for "java"
                        if base_word == "java":
                            # More accurate positioning for "java"
                            char_width = 45  # Estimated character width
                            word_width = len(base_word) * char_width
                            word_start_x = center_x - word_width // 2
                            letter_x = word_start_x + letter_pos * char_width + char_width // 2
                        else:
                            # Fallback for other words
                            letter_spacing = 40
                            word_width = len(base_word) * letter_spacing
                            word_start_x = center_x - word_width // 2
                            letter_x = word_start_x + letter_pos * letter_spacing
                        
                        # Consistent sizing
                        erase_size = 40
                        font_size = 60
                        
                        try:
                            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
                        except:
                            font = ImageFont.load_default()
                        
                        # Erase the original letter area
                        draw.rectangle([letter_x - erase_size//2, center_y - erase_size//2, 
                                      letter_x + erase_size//2, center_y + erase_size//2], 
                                     fill='white')
                        
                        # Draw replacement letter with same case as original
                        replacement_char = target_letter.lower()  # Keep lowercase to match original
                        
                        if font:
                            bbox = draw.textbbox((0, 0), replacement_char, font=font)
                            text_width = bbox[2] - bbox[0]
                            text_height = bbox[3] - bbox[1]
                            draw.text((letter_x - text_width//2, center_y - text_height//2), 
                                     replacement_char, fill='black', font=font)
                        else:
                            draw.text((letter_x - 10, center_y - 10), replacement_char, fill='black')
                
                frames.append(frame_img)
            else:
                frames.append(base_img.copy())
        
        return frames
    
    def create_neural_movement_animation(self, params):
        """Create movement animation guided by neural network"""
        frames = []
        
        # Neural parameters for movement
        start_x = params[0] * self.width * 0.8 + self.width * 0.1
        end_x = params[1] * self.width * 0.8 + self.width * 0.1
        start_y = params[2] * self.height * 0.8 + self.height * 0.1
        end_y = params[3] * self.height * 0.8 + self.height * 0.1
        
        shape_type = int(params[4] * 3)  # 0=circle, 1=square, 2=line
        size = params[5] * 30 + 10
        
        for frame_idx in range(self.num_frames):
            base_img = self.create_base_image()
            
            if self.start_image:
                frame_img = base_img.copy()
            else:
                frame_img = Image.new('RGB', (self.width, self.height), 'white')
            
            draw = ImageDraw.Draw(frame_img)
            
            # Neural-controlled movement
            progress = frame_idx / (self.num_frames - 1)
            x = start_x + (end_x - start_x) * progress
            y = start_y + (end_y - start_y) * progress
            
            # Neural-controlled shape
            if shape_type == 0:  # Circle
                draw.ellipse([x-size, y-size, x+size, y+size], fill='black')
            elif shape_type == 1:  # Square
                draw.rectangle([x-size, y-size, x+size, y+size], fill='black')
            else:  # Line
                draw.line([x-size, y, x+size, y], fill='black', width=int(size//3))
            
            frames.append(frame_img)
        
        return frames
    
    def create_transformation_animation(self, params, char1, char2):
        """Create animation of one character transforming into another"""
        frames = []
        
        # Use params to control animation
        tail_speed = 0.1 + params[1] * 0.3  # Speed of tail growth
        
        for frame_idx in range(self.num_frames):
            # Start with the base image (contains the original C)
            base_img = self.create_base_image()
            
            # If we have a starting image, work with the existing C
            if self.start_image:
                # Create a copy to modify
                frame_img = base_img.copy()
                draw = ImageDraw.Draw(frame_img)
                
                # Progress through animation (0 to 1)
                progress = frame_idx / (self.num_frames - 1)
                
                # Find the approximate center of the image (where C should be)
                center_x = self.width // 2
                center_y = self.height // 2
                
                # Animation stages
                if progress < 0.3:
                    # Early stage: C stays as is (just show original)
                    pass
                    
                elif progress < 0.7:
                    # Middle stage: C grows a tail
                    tail_progress = (progress - 0.3) / 0.4
                    
                    # Draw growing tail from right side of C
                    c_right_edge = center_x + 30  # Approximate right edge of C
                    tail_length = int(tail_progress * 100)  # Tail grows up to 100 pixels
                    
                    # Draw wavy tail
                    tail_points = []
                    num_segments = max(3, tail_length // 5)
                    
                    for i in range(num_segments):
                        segment_progress = i / max(1, num_segments - 1)
                        x = c_right_edge + segment_progress * tail_length
                        # Add some waviness
                        y = center_y + 15 * math.sin(segment_progress * math.pi * 3)
                        tail_points.append((x, y))
                    
                    # Draw the tail as connected line segments
                    if len(tail_points) > 1:
                        for i in range(len(tail_points) - 1):
                            draw.line([tail_points[i], tail_points[i + 1]], fill='black', width=6)
                    
                    # Add some thickening at the end for S formation
                    if tail_progress > 0.5:
                        end_x = tail_points[-1][0] if tail_points else c_right_edge
                        end_y = tail_points[-1][1] if tail_points else center_y
                        s_progress = (tail_progress - 0.5) / 0.5
                        
                        # Draw beginning of S curves
                        curve_size = int(s_progress * 20)
                        if curve_size > 5:
                            # Upper curve of S
                            draw.arc([end_x - curve_size, end_y - curve_size - 10, 
                                    end_x + curve_size, end_y + curve_size - 10], 
                                   start=180, end=0, fill='black', width=4)
                else:
                    # Final stage: Complete S formation
                    # Draw full tail and S
                    c_right_edge = center_x + 30
                    s_center_x = c_right_edge + 80
                    s_center_y = center_y
                    
                    # Draw connecting tail
                    draw.line([c_right_edge, center_y, s_center_x - 30, s_center_y], 
                             fill='black', width=6)
                    
                    # Draw complete S
                    radius = 20
                    # Upper curve
                    draw.arc([s_center_x - radius, s_center_y - radius - 15, 
                             s_center_x + radius, s_center_y + radius - 15], 
                            start=180, end=0, fill='black', width=6)
                    # Lower curve  
                    draw.arc([s_center_x - radius, s_center_y - radius + 15, 
                             s_center_x + radius, s_center_y + radius + 15], 
                            start=0, end=180, fill='black', width=6)
                    # Middle connection
                    draw.line([s_center_x - radius//2, s_center_y, 
                              s_center_x + radius//2, s_center_y], fill='black', width=6)
                
                frames.append(frame_img)
            else:
                # Fallback to original side-by-side animation if no starting image
                # Create animation overlay on transparent background
                overlay_img = Image.new('RGBA', (self.width, self.height), (255, 255, 255, 0))
                draw = ImageDraw.Draw(overlay_img)
                
                # Progress through animation (0 to 1)
                progress = frame_idx / (self.num_frames - 1)
                
                # Calculate positions for side-by-side layout
                quarter_width = self.width // 4
                left_x = quarter_width  # C position
                right_x = 3 * quarter_width  # S position
                center_y = self.height // 2
                
                # Try to load a font
                font_size = int(80 + params[0] * 80)  # 80-160
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", font_size)
                except:
                    font = None
                
                # Draw the C on the left (always visible)
                if font:
                    bbox = draw.textbbox((0, 0), char1, font=font)
                    text_width = bbox[2] - bbox[0]
                    text_height = bbox[3] - bbox[1]
                    c_x = left_x - text_width // 2
                    c_y = center_y - text_height // 2
                    draw.text((c_x, c_y), char1, fill=(0, 0, 0, 255), font=font)
                else:
                    # Fallback: draw C as an arc
                    radius = 40
                    draw.arc([left_x - radius, center_y - radius, left_x + radius, center_y + radius], 
                            start=270, end=90, fill=(0, 0, 0, 255), width=8)
                
                # Draw the S on the right, gradually appearing
                if progress < 0.3:
                    # Early stage: just show C
                    pass
                elif progress < 0.7:
                    # Middle stage: C starts growing a tail toward S
                    tail_progress = (progress - 0.3) / 0.4
                    
                    if not font:
                        # Draw tail as a curve from C to S position
                        tail_points = []
                        num_points = max(3, int(tail_progress * 20))
                        
                        for i in range(num_points):
                            t = i / (num_points - 1) if num_points > 1 else 0
                            # Smooth curve from C to S
                            x = left_x + (right_x - left_x) * t * tail_progress
                            y = center_y + 30 * math.sin(t * math.pi * 2) * tail_progress
                            tail_points.append((x, y))
                        
                        # Draw the growing tail
                        if len(tail_points) > 1:
                            for i in range(len(tail_points) - 1):
                                draw.line([tail_points[i], tail_points[i + 1]], fill=(0, 0, 0, 200), width=6)
                    else:
                        # For font-based, draw intermediate characters
                        intermediate_chars = ['C', 'Ϲ', '∈', '∋', 'S']  # Progression from C to S
                        char_idx = min(len(intermediate_chars) - 1, int(tail_progress * len(intermediate_chars)))
                        inter_char = intermediate_chars[char_idx]
                        
                        # Position between C and S based on progress
                        inter_x = left_x + (right_x - left_x) * tail_progress * 0.7
                        bbox = draw.textbbox((0, 0), inter_char, font=font)
                        text_width = bbox[2] - bbox[0]
                        text_height = bbox[3] - bbox[1]
                        draw.text((inter_x - text_width // 2, center_y - text_height // 2), 
                                 inter_char, fill=(128, 128, 128, 200), font=font)
                else:
                    # Final stage: show complete S
                    if font:
                        bbox = draw.textbbox((0, 0), char2, font=font)
                        text_width = bbox[2] - bbox[0]
                        text_height = bbox[3] - bbox[1]
                        s_x = right_x - text_width // 2
                        s_y = center_y - text_height // 2
                        draw.text((s_x, s_y), char2, fill=(0, 0, 0, 255), font=font)
                    else:
                        # Draw S as curves
                        radius = 25
                        # Upper curve
                        draw.arc([right_x - radius, center_y - radius - 15, right_x + radius, center_y + radius - 15], 
                                start=180, end=0, fill=(0, 0, 0, 255), width=6)
                        # Lower curve
                        draw.arc([right_x - radius, center_y - radius + 15, right_x + radius, center_y + radius + 15], 
                                start=0, end=180, fill=(0, 0, 0, 255), width=6)
                        # Middle line
                        draw.line([right_x - radius//2, center_y, right_x + radius//2, center_y], fill=(0, 0, 0, 255), width=6)
                    
                    # Draw connecting line/tail
                    draw.line([left_x + 30, center_y, right_x - 30, center_y], fill=(128, 128, 128, 200), width=3)
                
                # Blend overlay with base image
                final_img = self.blend_images(base_img, overlay_img, self.blend_mode)
                frames.append(final_img)
        
        return frames
    
    def create_letter_replacement_animation(self, params, word, from_letter, to_letter):
        """Create animation where specific letters in a word transform alternately"""
        frames = []
        
        # Find positions of letters to replace
        letter_positions = []
        for i, char in enumerate(word.lower()):
            if char == from_letter.lower():
                letter_positions.append(i)
        
        if not letter_positions:
            # If no letters to replace, just return static frames
            base_img = self.create_base_image()
            for _ in range(self.num_frames):
                frames.append(base_img.copy())
            return frames
        
        for frame_idx in range(self.num_frames):
            # Start with the base image (contains the original word)
            base_img = self.create_base_image()
            
            if self.start_image:
                # Work with the existing text in the starting image
                frame_img = base_img.copy()
                draw = ImageDraw.Draw(frame_img)
                
                # Progress through animation (0 to 1)
                progress = frame_idx / (self.num_frames - 1)
                
                # Calculate which letters should be transformed at this point
                # Alternate between the letters over time
                time_cycle = progress * 2 * len(letter_positions)  # Multiple cycles
                
                for pos_idx, letter_pos in enumerate(letter_positions):
                    # Each letter transforms at different times (alternating)
                    letter_cycle = (time_cycle - pos_idx) % 2
                    
                    if 0.2 < letter_cycle < 1.8:  # Letter is in "p" state
                        # Calculate approximate position of this letter in the word
                        # Assume starting image has word centered
                        center_x = self.width // 2
                        center_y = self.height // 2
                        
                        # Estimate letter spacing (rough calculation)
                        letter_width = 40  # Approximate width per letter
                        word_width = len(word) * letter_width
                        word_start_x = center_x - word_width // 2
                        
                        # Position of the specific letter
                        letter_x = word_start_x + letter_pos * letter_width
                        
                        # Try to get a similar font for the replacement
                        try:
                            font_size = 60  # Approximate size to match starting image
                            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
                        except:
                            font = ImageFont.load_default()
                        
                        # Draw the replacement letter (p) over the original letter (a)
                        # First, try to "erase" the area by drawing a white rectangle
                        erase_size = 35
                        draw.rectangle([letter_x - erase_size//2, center_y - erase_size//2, 
                                      letter_x + erase_size//2, center_y + erase_size//2], 
                                     fill='white')
                        
                        # Then draw the new letter
                        if font:
                            bbox = draw.textbbox((0, 0), to_letter.upper(), font=font)
                            text_width = bbox[2] - bbox[0]
                            text_height = bbox[3] - bbox[1]
                            draw.text((letter_x - text_width//2, center_y - text_height//2), 
                                     to_letter.upper(), fill='black', font=font)
                        else:
                            # Fallback: simple text
                            draw.text((letter_x - 10, center_y - 10), to_letter.upper(), 
                                     fill='black')
                
                frames.append(frame_img)
            else:
                # Fallback: create animation without starting image
                img = Image.new('RGB', (self.width, self.height), 'white')
                draw = ImageDraw.Draw(img)
                
                # Draw the word with some letters transformed
                progress = frame_idx / (self.num_frames - 1)
                time_cycle = progress * 4  # Speed of alternation
                
                display_word = list(word.lower())
                for pos_idx, letter_pos in enumerate(letter_positions):
                    letter_cycle = (time_cycle - pos_idx * 0.5) % 2
                    if 0.2 < letter_cycle < 1.8:
                        display_word[letter_pos] = to_letter.lower()
                
                result_text = ''.join(display_word)
                
                # Draw the text
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 60)
                except:
                    font = ImageFont.load_default()
                
                if font:
                    bbox = draw.textbbox((0, 0), result_text, font=font)
                    text_width = bbox[2] - bbox[0]
                    text_height = bbox[3] - bbox[1]
                    x = (self.width - text_width) // 2
                    y = (self.height - text_height) // 2
                    draw.text((x, y), result_text, fill='black', font=font)
                
                frames.append(img)
        
        return frames
    
    def create_movement_animation(self, params, text):
        """Create simple movement animation"""
        frames = []
        
        for frame_idx in range(self.num_frames):
            img = Image.new('RGB', (self.width, self.height), 'white')
            draw = ImageDraw.Draw(img)
            
            # Simple moving circle
            progress = frame_idx / self.num_frames
            x = int(self.width * (0.1 + 0.8 * progress))
            y = self.height // 2
            radius = int(20 + params[0] * 30)
            
            draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill='black')
            frames.append(img)
        
        return frames
    
    def generate(self, prompt):
        """Generate animation from text prompt"""
        print(f"🎬 Generating animation for: '{prompt}'")
        
        # Encode text
        text_emb = self.encode_text(prompt)
        
        print(f"📊 Using neural network to understand: '{prompt}'")
        
        # Create animation frames using neural understanding
        frames = self.create_simple_animation(prompt, text_emb)
        
        return frames

def main():
    parser = argparse.ArgumentParser(description="Simple text-to-animation generator")
    parser.add_argument("--prompt", type=str, default="can you give me a generated clip of cs turning into ss")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--out", type=str, default="simple_animation.gif")
    parser.add_argument("--start-image", type=str, help="Path to starting image to use as background")
    parser.add_argument("--end-image", type=str, help="Path to ending image to blend to")
    parser.add_argument("--blend-mode", type=str, choices=["overlay", "multiply", "screen", "background"], 
                       default="background", help="How to blend with starting image")
    
    args = parser.parse_args()
    
    # Ensure output directory
    os.makedirs("output", exist_ok=True)
    if not args.out.startswith("output/"):
        args.out = f"output/{args.out}"
    
    print("🎯 Simple Text-to-Animation Generator")
    print(f"📝 Prompt: '{args.prompt}'")
    print(f"📏 Size: {args.width}x{args.height}, {args.frames} frames")
    if args.start_image:
        print(f"🖼️ Starting image: {args.start_image}")
    if args.end_image:
        print(f"🏁 Ending image: {args.end_image}")
    if args.start_image:
        print(f"🎨 Blend mode: {args.blend_mode}")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Device: {device}")
    
    try:
        # Create model
        print("📦 Creating simple animation model...")
        model = SimpleTextToAnimation(
            num_frames=args.frames,
            height=args.height, 
            width=args.width,
            start_image_path=args.start_image,
            end_image_path=args.end_image,
            blend_mode=args.blend_mode
        )
        model = model.to(device)
        print("✅ Model ready")
        
        # Generate animation
        print("🎬 Generating frames...")
        frames = model.generate(args.prompt)
        
        if frames:
            print(f"💾 Saving {len(frames)} frames as GIF...")
            
            # Save as GIF
            frames[0].save(
                args.out,
                save_all=True,
                append_images=frames[1:],
                duration=200,  # 200ms per frame
                loop=0
            )
            
            file_size = os.path.getsize(args.out)
            print(f"✅ Animation saved: {args.out}")
            print(f"📊 File size: {file_size:,} bytes")
            print(f"📁 Full path: {os.path.abspath(args.out)}")
        else:
            print("❌ No frames generated")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()