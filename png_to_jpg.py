import os
import cv2
import shutil

# Source directory with PNG files
src_dir = "/home/sky/datasets/extracted_frames/P1_WIN/round_002"

# Temporary directory for JPG files
temp_dir = "/home/sky/tekk/samurai/jpg"

# Final destination directory
dst_dir = "/home/sky/tekk/samurai/data/frames/round_002"

# Create directories if they don't exist
os.makedirs(temp_dir, exist_ok=True)
os.makedirs(dst_dir, exist_ok=True)

# Convert all PNG files to JPG
png_files = [f for f in os.listdir(src_dir) if f.lower().endswith('.png')]
png_files.sort()  # Sort to ensure consistent ordering
print(f"Found {len(png_files)} PNG files to convert...")

for i, fname in enumerate(png_files):
    src_path = os.path.join(src_dir, fname)
    
    # Read PNG image
    img = cv2.imread(src_path)
    
    if img is not None:
        # Create sequential JPG filename (0000.jpg, 0001.jpg, etc.)
        jpg_name = f"{i:04d}.jpg"
        temp_path = os.path.join(temp_dir, jpg_name)
        
        # Save as JPG with high quality
        cv2.imwrite(temp_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        if (i + 1) % 100 == 0:
            print(f"Converted {i + 1}/{len(png_files)} files...")
    else:
        print(f"Failed to read: {fname}")

print(f"Conversion complete! {len(png_files)} files converted to {temp_dir}")

# Move all JPG files to final destination
print("Moving files to final destination...")
jpg_files = [f for f in os.listdir(temp_dir) if f.lower().endswith('.jpg')]

for jpg_file in jpg_files:
    src_path = os.path.join(temp_dir, jpg_file)
    dst_path = os.path.join(dst_dir, jpg_file)
    shutil.move(src_path, dst_path)

print(f"All {len(jpg_files)} files moved to {dst_dir}")
print(f"Files renamed to sequential format: 0000.jpg, 0001.jpg, ..., {len(png_files)-1:04d}.jpg")

# Clean up temporary directory
os.rmdir(temp_dir)
print("Temporary directory cleaned up.")