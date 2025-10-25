#!/usr/bin/env python3
"""
Create a simple starting image with the letter C
"""
from PIL import Image, ImageDraw, ImageFont
import os

def create_text_image(text, width=512, height=256, output_path=None):
    """Create an image with the specified text"""
    
    if output_path is None:
        output_path = f"starting_{text.lower().replace(' ', '_')}.png"
    
    # Create white background
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    
    # Try to get a large font - scale based on text length
    try:
        # Try to find a system font
        base_font_size = min(width, height) // 2
        # Adjust font size based on text length
        font_size = max(20, int(base_font_size / max(1, len(text) * 0.3)))
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            # Fallback font
            font_size = max(20, int(base_font_size / max(1, len(text) * 0.3)))
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            # Use default font if no system fonts found
            font = ImageFont.load_default()
    
    # Get text dimensions
    # Get text dimensions
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Center the text
    x = (width - text_width) // 2
    y = (height - text_height) // 2
    
    # Draw the text in black
    draw.text((x, y), text, fill='black', font=font)
    
    # Save the image
    img.save(output_path)
    print(f"✅ Created starting image: {output_path}")
    print(f"   Size: {width}x{height}")
    print(f"   Text: '{text}'")
    
    return output_path

def create_compact_text_image(text, output_path=None):
    """Create a compact image with minimal whitespace around text"""
    
    if output_path is None:
        output_path = f"compact_{text.lower().replace(' ', '_')}.png"
    
    # Start with a temporary large canvas to measure text
    temp_img = Image.new('RGB', (1000, 500), 'white')
    temp_draw = ImageDraw.Draw(temp_img)
    
    # Try to get a large font
    try:
        # Use a larger font since we're making compact images
        font_size = 120  # Larger base font size
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
    
    # Get actual text dimensions
    bbox = temp_draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Create compact image with minimal padding
    padding = 10
    compact_width = text_width + padding * 2
    compact_height = text_height + padding * 2
    
    # Create the final compact image
    img = Image.new('RGB', (compact_width, compact_height), 'white')
    draw = ImageDraw.Draw(img)
    
    # Draw the text
    x = padding
    y = padding
    draw.text((x, y), text, fill='black', font=font)
    
    # Save the image
    img.save(output_path)
    print(f"✅ Created compact image: {output_path}")
    print(f"   Size: {compact_width}x{compact_height}")
    print(f"   Text: '{text}'")
    print(f"   Padding: {padding}px")
    
    return output_path

if __name__ == "__main__":
    # Create starting images
    
    # Create the word "java" 
    create_text_image("java", width=512, height=256, output_path="starting_java.png")
    
    # Create compact version with no whitespace
    create_compact_text_image("java", output_path="compact_java.png")
    
    # Create the transformed word "jpvp" (java with a->p)
    create_text_image("jpvp", width=512, height=256, output_path="ending_jpvp.png")
    
    # Create compact version of jpvp
    create_compact_text_image("jpvp", output_path="compact_jpvp.png")
    
    # Create the original C
    create_text_image("C", width=512, height=256, output_path="starting_c.png")
    
    # Create compact C
    create_compact_text_image("C", output_path="compact_c.png")
    
    # Create the S for C transformation
    create_text_image("S", width=512, height=256, output_path="ending_s.png")
    
    # Create compact S
    create_compact_text_image("S", output_path="compact_s.png")
    
    # Also create smaller versions for testing
    create_text_image("java", width=256, height=128, output_path="starting_java_small.png")
    create_text_image("jpvp", width=256, height=128, output_path="ending_jpvp_small.png")
    create_text_image("C", width=256, height=128, output_path="starting_c_small.png")
    create_text_image("S", width=256, height=128, output_path="ending_s_small.png")