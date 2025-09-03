import cv2
import numpy as np
import os
import argparse

def combine_and_create_masks(p1_mask_path, p2_mask_path, output_path):
    """
    Combines player masks and creates a 3-class mask 
    (player 1, player 2, background).
    """
    # Load the masks
    mask_p1 = cv2.imread(p1_mask_path, cv2.IMREAD_GRAYSCALE)
    mask_p2 = cv2.imread(p2_mask_path, cv2.IMREAD_GRAYSCALE)

    if mask_p1 is None or mask_p2 is None:
        print(f"Warning: Could not read masks for {p1_mask_path} or {p2_mask_path}")
        return

    # Get the height and width from the first mask
    h, w = mask_p1.shape

    # Create a new 3-channel image for the combined mask
    # We will use different colors for each class:
    # Background (class 0): Black (0, 0, 0) - This is the default
    # Player 1 (class 1): Blue (255, 0, 0)
    # Player 2 (class 2): Green (0, 255, 0)
    final_mask = np.zeros((h, w, 3), dtype=np.uint8)

    # Where the player 1 mask is not black, color it blue
    final_mask[mask_p1 > 0] = [255, 0, 0]  # Blue for P1

    # Where the player 2 mask is not black, color it green
    # This will overwrite P1 if they overlap, which is acceptable
    final_mask[mask_p2 > 0] = [0, 255, 0]  # Green for P2

    # Save the final combined mask
    cv2.imwrite(output_path, final_mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine player masks into a single 3-class mask.")
    parser.add_argument('--p1_dir', required=True, help='Directory containing masks for player 1.')
    parser.add_argument('--p2_dir', required=True, help='Directory containing masks for player 2.')
    parser.add_argument('--output_dir', required=True, help='Directory to save the combined masks.')
    args = parser.parse_args()

    # Create the output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    # Get the list of mask files from the player 1 directory
    p1_mask_files = sorted(os.listdir(args.p1_dir))

    print(f"Found {len(p1_mask_files)} masks to process.")

    for mask_filename in p1_mask_files:
        p1_path = os.path.join(args.p1_dir, mask_filename)
        p2_path = os.path.join(args.p2_dir, mask_filename) # Assumes same filename for both players

        if os.path.exists(p2_path):
            output_filepath = os.path.join(args.output_dir, mask_filename)
            combine_and_create_masks(p1_path, p2_path, output_filepath)
        else:
            print(f"Warning: Mask for player 2 not found: {p2_path}")
            # Create empty mask or skip this frame
            continue

    print("Processing complete!")
    print(f"Combined masks saved in: {args.output_dir}")