#!/usr/bin/env python3
"""
Create compact java image with matching spacing
"""
from PIL import Image, ImageDraw, ImageFont

def create_compact_java():
    """Create a compact java image with balanced spacing"""
    
    text = "java"
    output_path = "compact_java.png"
    
    # Start with a temporary large canvas to measure text
    temp_img = Image.new('RGB', (1000, 500), 'white')
    temp_draw = ImageDraw.Draw(temp_img)
    
    # Try to get a large font
    try:
        font_size = 120
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
    
    # Get actual text dimensions and positioning info
    bbox = temp_draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    
    # Get font metrics for better positioning
    ascent, descent = font.getmetrics()
    
    # Create compact image with custom padding (same as jpvp)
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
    y = padding_top
    draw.text((x, y), text, fill='black', font=font)
    
    # Save the image
    img.save(output_path)
    print(f"✅ Created compact image: {output_path}")
    print(f"   Size: {compact_width}x{compact_height}")
    print(f"   Text: '{text}'")
    print(f"   Padding: top={padding_top}px, bottom={padding_bottom}px, sides={padding_horizontal}px")
    
    return output_path

if __name__ == "__main__":
    create_compact_java()