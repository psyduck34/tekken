import os
import cv2

def convert_png_to_jpg(src_dir, dst_dir):
    """Convert PNG files to JPG with sequential naming"""
    
    # Create destination directory if it doesn't exist
    os.makedirs(dst_dir, exist_ok=True)
    
    # Get all PNG files and sort them
    png_files = [f for f in os.listdir(src_dir) if f.lower().endswith('.png')]
    png_files.sort()
    
    print(f"Found {len(png_files)} PNG files in {src_dir}")
    
    for i, fname in enumerate(png_files):
        src_path = os.path.join(src_dir, fname)
        
        # Read PNG image
        img = cv2.imread(src_path)
        
        if img is not None:
            # Create sequential JPG filename
            jpg_name = f"{i:04d}.jpg"
            dst_path = os.path.join(dst_dir, jpg_name)
            
            # Save as JPG with high quality
            cv2.imwrite(dst_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            if (i + 1) % 100 == 0:
                print(f"Converted {i + 1}/{len(png_files)} files...")
        else:
            print(f"Failed to read: {fname}")
    
    print(f"Conversion complete for {src_dir}!")
    return len(png_files)

# Base directories
src_base = "/home/sky/datasets/extracted_frames"
dst_base = "/home/sky/tekk/samurai/jpg"

# Process P1_WIN and P2_WIN
for outcome in ["P1_WIN", "P2_WIN"]:
    outcome_src = os.path.join(src_base, outcome)
    outcome_dst = os.path.join(dst_base, outcome)
    
    if os.path.exists(outcome_src):
        print(f"\nProcessing {outcome}...")
        
        # Get all round directories
        rounds = [d for d in os.listdir(outcome_src) if os.path.isdir(os.path.join(outcome_src, d))]
        rounds.sort()
        
        for round_dir in rounds:
            round_src = os.path.join(outcome_src, round_dir)
            round_dst = os.path.join(outcome_dst, round_dir)
            
            print(f"Converting {outcome}/{round_dir}...")
            frame_count = convert_png_to_jpg(round_src, round_dst)
            print(f"{outcome}/{round_dir}: {frame_count} frames converted")
    else:
        print(f"Directory not found: {outcome_src}")

print(f"\nAll conversions complete!")
print(f"Directory structure created in: {dst_base}")
print("Structure: jpg/P1_WIN/round_XXX/0000.jpg, 0001.jpg, ...")
print("           jpg/P2_WIN/round_XXX/0000.jpg, 0001.jpg, ...")