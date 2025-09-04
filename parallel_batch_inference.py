import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

def run_single_inference(args):
    """Run inference for a single round"""
    outcome, round_dir, model_path, bbox_path, gpu_id = args
    
    # Set paths for this specific round
    video_path = f"data/frames/{outcome}/{round_dir}/"
    output_mask_p1 = f"masks/{outcome}_{round_dir}/player1"
    output_mask_p2 = f"masks/{outcome}_{round_dir}/player2"
    video_output = f"output/{outcome}_{round_dir}.mp4"
    
    # Create output directories
    os.makedirs(f"masks/{outcome}_{round_dir}", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    
    # Use sys.executable to ensure correct Python environment
    python_exe = sys.executable
    
    # Build command
    cmd = [
        python_exe, "scripts/demo.py",
        "--model_path", model_path,
        "--video_path", video_path,
        "--txt_path", bbox_path,
        "--output_mask_dir_p1", output_mask_p1,
        "--output_mask_dir_p2", output_mask_p2,
        "--video_output_path", video_output,
        "--save_to_video", "False"
    ]
    
    try:
        print(f"🚀 Starting {outcome}/{round_dir} on GPU {gpu_id}...")
        
        # Set environment variables including GPU assignment
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
        return f"✓ Successfully processed {outcome}/{round_dir} on GPU {gpu_id}"
    except subprocess.CalledProcessError as e:
        return f"✗ Error processing {outcome}/{round_dir}: {e.stderr}"

def run_parallel_inference():
    """Run inference for all rounds in parallel"""
    
    base_frames_dir = "/home/sky/tekk/samurai/data/frames"
    model_path = "checkpoints/sam2.1_hiera_large.pt"
    bbox_path = "data/bbox.txt"
    
    # Collect all tasks
    tasks = []
    
    for outcome in ["P1_WIN", "P2_WIN"]:
        outcome_dir = os.path.join(base_frames_dir, outcome)
        
        if not os.path.exists(outcome_dir):
            print(f"Directory not found: {outcome_dir}")
            continue
            
        # Get all round directories
        rounds = [d for d in os.listdir(outcome_dir) if os.path.isdir(os.path.join(outcome_dir, d)) and d.startswith('round_')]
        rounds.sort()
        
        for i, round_dir in enumerate(rounds):
            # Alternate between GPU 0 and GPU 1
            gpu_id = i % 2
            tasks.append((outcome, round_dir, model_path, bbox_path, gpu_id))
    
    print(f"Found {len(tasks)} rounds to process")
    
    #  
    max_workers = 6 # 8 per GPU
    print(f"Using {max_workers} parallel workers across 2 GPUs")
    
    # Run tasks in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {executor.submit(run_single_inference, task): task for task in tasks}
        
        completed = 0
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
                print(result)
                completed += 1
                print(f"Progress: {completed}/{len(tasks)} completed")
            except Exception as exc:
                outcome, round_dir = task[:2]
                print(f"✗ {outcome}/{round_dir} generated an exception: {exc}")
    
    print("\n🎉 Parallel batch inference completed!")

if __name__ == "__main__":
    run_parallel_inference()