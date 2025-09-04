import os
import subprocess
import sys

def run_inference_for_all_rounds():
    """Run inference for all rounds in P1_WIN and P2_WIN"""
    
    base_frames_dir = "/home/sky/tekk/samurai/data/frames"
    model_path = "checkpoints/sam2.1_hiera_large.pt"
    bbox_path = "data/bbox.txt"
    
    # Process both P1_WIN and P2_WIN
    for outcome in ["P1_WIN", "P2_WIN"]:
        outcome_dir = os.path.join(base_frames_dir, outcome)
        
        if not os.path.exists(outcome_dir):
            print(f"Directory not found: {outcome_dir}")
            continue
            
        print(f"\nProcessing {outcome}...")
        
        # Get all round directories
        rounds = [d for d in os.listdir(outcome_dir) if os.path.isdir(os.path.join(outcome_dir, d)) and d.startswith('round_')]
        rounds.sort()
        
        for round_dir in rounds:
            print(f"\nRunning inference for {outcome}/{round_dir}...")
            
            # Set paths for this specific round
            video_path = f"data/frames/{outcome}/{round_dir}/"
            output_mask_p1 = f"masks/{outcome}_{round_dir}/player1"
            output_mask_p2 = f"masks/{outcome}_{round_dir}/player2"
            video_output = f"output/{outcome}_{round_dir}.mp4"
            
            # Create output directories
            os.makedirs(f"masks/{outcome}_{round_dir}", exist_ok=True)
            os.makedirs("output", exist_ok=True)
            
            # Build command
            cmd = [
                "python", "scripts/demo.py",
                "--model_path", model_path,
                "--video_path", video_path,
                "--txt_path", bbox_path,
                "--output_mask_dir_p1", output_mask_p1,
                "--output_mask_dir_p2", output_mask_p2,
                "--video_output_path", video_output,
                "--save_to_video", "False"
            ]
            
            # Run the command
            try:
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                print(f"✓ Successfully processed {outcome}/{round_dir}")
            except subprocess.CalledProcessError as e:
                print(f"✗ Error processing {outcome}/{round_dir}:")
                print(f"Error: {e.stderr}")
                continue
    
    print("\n🎉 Batch inference completed!")

if __name__ == "__main__":
    run_inference_for_all_rounds()import os
import subprocess
import sys

def run_inference_for_all_rounds():
    """Run inference for all rounds in P1_WIN and P2_WIN"""
    
    base_frames_dir = "/home/sky/tekk/samurai/data/frames"
    model_path = "checkpoints/sam2.1_hiera_large.pt"
    bbox_path = "data/bbox.txt"
    
    # Process both P1_WIN and P2_WIN
    for outcome in ["P1_WIN", "P2_WIN"]:
        outcome_dir = os.path.join(base_frames_dir, outcome)
        
        if not os.path.exists(outcome_dir):
            print(f"Directory not found: {outcome_dir}")
            continue
            
        print(f"\nProcessing {outcome}...")
        
        # Get all round directories
        rounds = [d for d in os.listdir(outcome_dir) if os.path.isdir(os.path.join(outcome_dir, d)) and d.startswith('round_')]
        rounds.sort()
        
        for round_dir in rounds:
            print(f"\nRunning inference for {outcome}/{round_dir}...")
            
            # Set paths for this specific round
            video_path = f"data/frames/{outcome}/{round_dir}/"
            output_mask_p1 = f"masks/{outcome}_{round_dir}/player1"
            output_mask_p2 = f"masks/{outcome}_{round_dir}/player2"
            video_output = f"output/{outcome}_{round_dir}.mp4"
            
            # Create output directories
            os.makedirs(f"masks/{outcome}_{round_dir}", exist_ok=True)
            os.makedirs("output", exist_ok=True)
            
            # Build command
            cmd = [
                "python", "scripts/demo.py",
                "--model_path", model_path,
                "--video_path", video_path,
                "--txt_path", bbox_path,
                "--output_mask_dir_p1", output_mask_p1,
                "--output_mask_dir_p2", output_mask_p2,
                "--video_output_path", video_output,
                "--save_to_video", "False"
            ]
            
            # Run the command
            try:
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                print(f"✓ Successfully processed {outcome}/{round_dir}")
            except subprocess.CalledProcessError as e:
                print(f"✗ Error processing {outcome}/{round_dir}:")
                print(f"Error: {e.stderr}")
                continue
    
    print("\n🎉 Batch inference completed!")

if __name__ == "__main__":
    run_inference_for_all_rounds()
