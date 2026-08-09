import os
import json
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
GALLERY_DIR = os.path.join(PROJECT_DIR, "static", "gallery")
METADATA_FILE = os.path.join(PROJECT_DIR, "static", "gallery_metadata.json")

os.makedirs(GALLERY_DIR, exist_ok=True)

# Curated dataset categories reflecting WANG and ImageCLEF benchmarks
SAMPLE_ITEMS = [
    {
        "id": "wang_flower_01",
        "title": "Red Rose in Blossom",
        "category": "WANG - Flowers",
        "tags": ["flower", "rose", "red", "blossom", "nature"],
        "primary_color": (220, 20, 60),
        "secondary_color": (34, 139, 34),
        "shape": "rose"
    },
    {
        "id": "wang_flower_02",
        "title": "Yellow Sunflower Meadow",
        "category": "WANG - Flowers",
        "tags": ["flower", "sunflower", "yellow", "meadow", "summer"],
        "primary_color": (255, 215, 0),
        "secondary_color": (139, 69, 19),
        "shape": "sunflower"
    },
    {
        "id": "wang_animal_01",
        "title": "African Elephant in Savanna",
        "category": "WANG - Animals",
        "tags": ["animal", "elephant", "savanna", "wildlife", "safari"],
        "primary_color": (112, 128, 144),
        "secondary_color": (218, 165, 32),
        "shape": "elephant"
    },
    {
        "id": "wang_animal_02",
        "title": "Bengal Tiger in Jungle",
        "category": "WANG - Animals",
        "tags": ["animal", "tiger", "orange", "stripes", "wildlife"],
        "primary_color": (255, 140, 0),
        "secondary_color": (47, 79, 79),
        "shape": "tiger"
    },
    {
        "id": "wang_landscape_01",
        "title": "Snowy Mountain Peak at Sunset",
        "category": "WANG - Landscapes",
        "tags": ["landscape", "mountain", "snow", "sunset", "sky"],
        "primary_color": (75, 0, 130),
        "secondary_color": (255, 127, 80),
        "shape": "mountain"
    },
    {
        "id": "wang_landscape_02",
        "title": "Tropical Ocean Beach & Palms",
        "category": "WANG - Landscapes",
        "tags": ["landscape", "beach", "ocean", "blue", "palm"],
        "primary_color": (0, 191, 255),
        "secondary_color": (240, 230, 140),
        "shape": "beach"
    },
    {
        "id": "wang_building_01",
        "title": "Ancient Greek Temple Ruins",
        "category": "WANG - Buildings",
        "tags": ["building", "temple", "architecture", "ancient", "stone"],
        "primary_color": (205, 133, 63),
        "secondary_color": (135, 206, 235),
        "shape": "temple"
    },
    {
        "id": "wang_building_02",
        "title": "Modern Glass Skyscraper",
        "category": "WANG - Buildings",
        "tags": ["building", "skyscraper", "city", "glass", "modern"],
        "primary_color": (70, 130, 180),
        "secondary_color": (192, 192, 192),
        "shape": "skyscraper"
    },
    {
        "id": "imageclef_med_01",
        "title": "Chest X-Ray Radiograph",
        "category": "ImageCLEF - Medical",
        "tags": ["medical", "x-ray", "chest", "lungs", "radiology"],
        "primary_color": (30, 30, 30),
        "secondary_color": (220, 220, 220),
        "shape": "xray"
    },
    {
        "id": "imageclef_med_02",
        "title": "Brain MRI Scan Cross Section",
        "category": "ImageCLEF - Medical",
        "tags": ["medical", "mri", "brain", "neuro", "scan"],
        "primary_color": (20, 20, 35),
        "secondary_color": (180, 200, 220),
        "shape": "mri"
    },
    {
        "id": "imageclef_urban_01",
        "title": "Futuristic Cyberpunk Street",
        "category": "ImageCLEF - Urban",
        "tags": ["urban", "cyberpunk", "neon", "city", "night"],
        "primary_color": (255, 0, 128),
        "secondary_color": (0, 255, 255),
        "shape": "cyberpunk"
    },
    {
        "id": "wang_artifact_01",
        "title": "Golden Egyptian Mask Artifact",
        "category": "WANG - Artifacts",
        "tags": ["artifact", "gold", "egyptian", "ancient", "museum"],
        "primary_color": (218, 165, 32),
        "secondary_color": (0, 0, 128),
        "shape": "mask"
    }
]

def render_sample_image(item, size=(512, 512)):
    """Renders a rich synthetic image matching the category features."""
    w, h = size
    img = Image.new("RGB", (w, h), item["secondary_color"])
    draw = ImageDraw.Draw(img)

    p_col = item["primary_color"]
    s_col = item["secondary_color"]
    shape = item["shape"]

    # Gradient-like background
    for y in range(h):
        r = int(s_col[0] + (p_col[0] - s_col[0]) * (y / h) * 0.4)
        g = int(s_col[1] + (p_col[1] - s_col[1]) * (y / h) * 0.4)
        b = int(s_col[2] + (p_col[2] - s_col[2]) * (y / h) * 0.4)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Center object shapes
    cx, cy = w // 2, h // 2

    if shape == "rose":
        # Draw layered flower petals
        for r in range(140, 20, -15):
            angle_offset = r * 0.1
            color = (min(255, p_col[0] + r//2), max(0, p_col[1] - r//4), max(0, p_col[2] - r//4))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        # Green stem & leaves
        draw.rectangle([cx - 10, cy + 80, cx + 10, h], fill=(34, 139, 34))
        draw.polygon([(cx - 80, cy + 120), (cx - 10, cy + 90), (cx - 10, cy + 130)], fill=(0, 100, 0))
    
    elif shape == "sunflower":
        # Yellow petals rays
        for i in range(16):
            angle = i * (2 * math.pi / 16)
            px = cx + int(180 * math.cos(angle))
            py = cy + int(180 * math.sin(angle))
            draw.line([(cx, cy), (px, py)], fill=(255, 215, 0), width=30)
        # Dark brown center
        draw.ellipse([cx - 80, cy - 80, cx + 80, cy + 80], fill=(101, 67, 33))

    elif shape in ["elephant", "tiger", "mask"]:
        # Animal/artifact stylized emblem
        draw.ellipse([cx - 160, cy - 140, cx + 160, cy + 140], fill=p_col, outline=(255, 255, 255), width=6)
        draw.polygon([(cx - 120, cy + 100), (cx, cy - 120), (cx + 120, cy + 100)], fill=s_col)
        draw.ellipse([cx - 50, cy - 50, cx + 50, cy + 50], fill=(255, 255, 255))
        draw.ellipse([cx - 25, cy - 25, cx + 25, cy + 25], fill=p_col)

    elif shape == "mountain":
        # Draw mountain peaks
        draw.polygon([(50, h), (cx - 60, 150), (cx + 100, h)], fill=(40, 40, 60))
        draw.polygon([(cx - 80, 150), (cx - 60, 150), (cx + 10, 220)], fill=(240, 240, 255)) # Snow cap
        draw.polygon([(cx - 40, h), (cx + 120, 100), (w - 30, h)], fill=(70, 70, 90))
        draw.polygon([(cx + 90, 140), (cx + 120, 100), (cx + 160, 180)], fill=(255, 255, 255))
        # Sun
        draw.ellipse([cx - 40, 70, cx + 40, 150], fill=(255, 165, 0))

    elif shape == "beach":
        # Sun, waves, palm
        draw.rectangle([0, h//2, w, h], fill=(0, 150, 214)) # Water
        draw.rectangle([0, h*3//4, w, h], fill=(238, 214, 175)) # Sand
        draw.ellipse([w - 140, 40, w - 40, 140], fill=(255, 230, 0)) # Sun
        # Palm trunk
        draw.line([(80, h*3//4), (120, 200)], fill=(139, 69, 19), width=18)
        # Leaves
        for dx, dy in [(-60, -40), (60, -40), (-80, 10), (80, 10)]:
            draw.line([(120, 200), (120 + dx, 200 + dy)], fill=(34, 139, 34), width=10)

    elif shape in ["temple", "skyscraper"]:
        # Architectural columns/towers
        if shape == "temple":
            draw.polygon([(60, 140), (w - 60, 140), (cx, 60)], fill=(180, 140, 100))
            draw.rectangle([80, 140, w - 80, 170], fill=(210, 180, 140))
            for x in range(100, w - 100, 60):
                draw.rectangle([x, 170, x + 30, h - 80], fill=(230, 210, 180))
            draw.rectangle([60, h - 80, w - 60, h - 40], fill=(180, 140, 100))
        else:
            # Skyscraper
            draw.rectangle([cx - 100, 80, cx + 100, h], fill=(30, 60, 90), outline=(0, 255, 255), width=3)
            for y in range(100, h - 50, 40):
                for x in range(cx - 80, cx + 70, 40):
                    draw.rectangle([x, y, x + 25, y + 25], fill=(200, 240, 255))

    elif shape in ["xray", "mri"]:
        # Medical scan pattern
        draw.rectangle([0, 0, w, h], fill=(15, 15, 20))
        # Inner anatomical structure
        draw.ellipse([cx - 140, cy - 160, cx + 140, cy + 160], fill=(40, 50, 65), outline=(180, 200, 220), width=4)
        for r in range(40, 120, 25):
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(140, 170, 200), width=3)
        # Crosshairs / markers
        draw.line([(cx - 160, cy), (cx + 160, cy)], fill=(0, 255, 200), width=1)
        draw.line([(cx, cy - 180), (cx, cy + 180)], fill=(0, 255, 200), width=1)

    elif shape == "cyberpunk":
        # Dark city with glowing neon shapes
        draw.rectangle([0, 0, w, h], fill=(10, 5, 25))
        # Buildings silhouette
        draw.rectangle([40, 180, 160, h], fill=(20, 15, 45))
        draw.rectangle([180, 100, 320, h], fill=(15, 10, 35))
        draw.rectangle([340, 220, 460, h], fill=(25, 20, 55))
        # Neon signs
        draw.rectangle([60, 200, 140, 280], fill=(255, 0, 128))
        draw.ellipse([210, 140, 290, 220], fill=(0, 255, 255))

    # Add text banner label at bottom for crisp dataset verification
    draw.rectangle([0, h - 50, w, h], fill=(0, 0, 0, 180))
    draw.text((20, h - 38), f"{item['title']} [{item['category']}]", fill=(255, 255, 255))

    return img

def main():
    metadata = []
    print(f"[Init] Rendering {len(SAMPLE_ITEMS)} sample gallery images...")
    
    for item in SAMPLE_ITEMS:
        filename = f"{item['id']}.jpg"
        filepath = os.path.join(GALLERY_DIR, filename)
        
        img = render_sample_image(item)
        # Apply quality enhancement filters matching page 52 of report
        img = img.filter(ImageFilter.SHARPEN)
        img.save(filepath, "JPEG", quality=95)
        
        item["filename"] = filename
        item["image_url"] = f"/static/gallery/{filename}"
        metadata.append(item)
        print(f"  + Created {filename} ({item['title']})")

    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"[Init] Metadata saved to {METADATA_FILE}")

if __name__ == "__main__":
    main()
