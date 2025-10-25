#!/usr/bin/env python3
"""
Create just the compact jpvp image
"""
from PIL import Image, ImageDraw, ImageFont

def create_compact_jpvp():
    """Create a compact image with minimal whitespace around jpvp"""
    
    text = "jpvp"
    output_path = "compact_jpvp.png"
    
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
    
    # Get actual text dimensions and positioning info
    bbox = temp_draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Get font metrics for better positioning
    ascent, descent = font.getmetrics()
    
    # Create compact image with custom padding
    padding_horizontal = 10
    padding_top = 5      # Less padding on top
    padding_bottom = 15  # More padding on bottom
    
    compact_width = text_width + padding_horizontal * 2
    compact_height = ascent + padding_top + padding_bottom
    
    # Create the final compact image
    img = Image.new('RGB', (compact_width, compact_height), 'white')
    draw = ImageDraw.Draw(img)
    
    # Draw the text with custom positioning
    x = padding_horizontal
    y = padding_top  # Position from top, font baseline will handle the rest
    draw.text((x, y), text, fill='black', font=font)
    
    # Save the image
    img.save(output_path)
    print(f"✅ Created compact image: {output_path}")
    print(f"   Size: {compact_width}x{compact_height}")
    print(f"   Text: '{text}'")
    print(f"   Padding: top={padding_top}px, bottom={padding_bottom}px, sides={padding_horizontal}px")
    
    return output_path

if __name__ == "__main__":
    create_compact_jpvp()