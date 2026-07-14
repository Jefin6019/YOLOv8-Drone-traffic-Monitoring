# ==============================================================================
# YOLOv8 Universal Pipeline: Drive Mount, Auto-GPU Detection, Train, and Test
# ==============================================================================
# Suitable for Google Colab, Kaggle, Local Machines, and GitHub Repositories.
# ==============================================================================

import os
import shutil
import torch
from ultralytics import YOLO

# ==============================================================================
# 1. ENVIRONMENT CONFIGURATION & PATH SETUP
# ==============================================================================
# Modify these paths to match your personal directory structure
DRIVE_BASE_DIR = "/content/drive/MyDrive/YOLOv8_Project"
DATA_YAML_PATH = f"{DRIVE_BASE_DIR}/data.yaml"
TEST_SOURCE_FILE = f"{DRIVE_BASE_DIR}/test_video.mp4" # Accepts .jpg, .png, .mp4, etc.
OUTPUT_DRIVE_DIR = f"{DRIVE_BASE_DIR}/outputs"

def setup_environment():
    """Mounts Google Drive automatically if running inside Google Colab."""
    print("=== Step 1: Environment & Cloud Storage Setup ===")
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("[INFO] Google Drive mounted successfully.")
    except ImportError:
        print("[INFO] Running on Local Machine / Non-Colab Environment. Skipping Drive mount.")

def get_compute_device():
    """Automatically detects and configures the best available hardware accelerator."""
    print("\n=== Step 2: Hardware Accelerator Check ===")
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"[GPU DETECTED] Using Hardware Acceleration: {device_name}")
        return 0  # Index 0 represents the primary CUDA GPU core
    else:
        print("[CPU DETECTED] No NVIDIA GPU found. Falling back to CPU processing.")
        print("[TIP] If using Colab, switch via: Runtime -> Change runtime type -> T4 GPU.")
        return "cpu"

# ==============================================================================
# 2. CORE TRAINING & TESTING PIPELINE
# ==============================================================================
def run_yolov8_pipeline():
    # Run structural and hardware configurations
    setup_environment()
    target_device = get_compute_device()
    
    # Create the safe backup folder structure inside Google Drive
    os.makedirs(OUTPUT_DRIVE_DIR, exist_ok=True)

    # Validate that data configuration file is accessible
    if not os.path.exists(DATA_YAML_PATH):
        print(f"\n[ERROR] '{DATA_YAML_PATH}' not found! Please check your file path.")
        return

    # --------------------------------------------------------------------------
    # PHASE A: TRAINING
    # --------------------------------------------------------------------------
    print("\n" + "="*60)
    print("PHASE A: INITIALIZING & TRAINING YOLOv8 MODEL")
    print("="*60)
    
    # Initialize basic YOLOv8 Nano framework (downloads yolov8n.pt if missing)
    model = YOLO("yolov8n.pt") 
    
    # Train the neural network
    model.train(
        data=DATA_YAML_PATH, 
        epochs=50, 
        imgsz=640, 
        batch=16, 
        device=target_device  # Dynamically passes 0 (GPU) or 'cpu'
    )
    
    # Standard local locations used by Ultralytics
    local_weights = "./runs/detect/train/weights/best.pt"
    drive_weights_backup = f"{OUTPUT_DRIVE_DIR}/best.pt"
    
    if os.path.exists(local_weights):
        shutil.copy(local_weights, drive_weights_backup)
        print("\n" + "="*60)
        print("TRAINING SUCCESSFUL: WEIGHTS SECURED")
        print(f"-> Local Runtime Target: {local_weights}")
        print(f"-> Persistent Cloud Backup: {drive_weights_backup}")
        print("="*60)
    else:
        print("\n[ERROR] Training weight production failed. Check internal execution logs.")
        return

    # --------------------------------------------------------------------------
    # PHASE B: VERIFICATION & INFERENCE TESTING
    # --------------------------------------------------------------------------
    print("\n" + "="*60)
    print("PHASE B: RUNNING VERIFICATION / INFERENCE TESTING")
    print("="*60)
    
    if not os.path.exists(TEST_SOURCE_FILE):
        print(f"[WARNING] Test target '{TEST_SOURCE_FILE}' not found. Skipping prediction phase.")
        return

    # Instantiate model using the newly optimized custom weights
    custom_model = YOLO(local_weights)
    
    # Execute computer vision tracking calculations
    custom_model.predict(
        source=TEST_SOURCE_FILE, 
        save=True,         # Draws bounding boxes and downloads visual outputs
        save_txt=True,     # Downloads standardized numeric text box matrices
        conf=0.25,         # Removes noise by filtering outputs under 25% confidence
        device=target_device
    )
    
    local_predict_folder = "./runs/detect/predict"
    drive_predict_backup = f"{OUTPUT_DRIVE_DIR}/predict_results"
    
    if os.path.exists(local_predict_folder):
        # Clean existing directory to prevent file overlapping collisions
        if os.path.exists(drive_predict_backup):
            shutil.rmtree(drive_predict_backup)
        
        # Clone complete local calculations folder back into Drive
        shutil.copytree(local_predict_folder, drive_predict_backup)
        
        print("\n" + "="*60)
        print("TESTING SUCCESSFUL: VISUAL OUTPUTS GENERATED")
        print(f"-> Local File Target: {local_predict_folder}")
        print(f"-> Persistent Cloud Directory: {drive_predict_backup}")
        print("="*60)
    else:
        print("\n[ERROR] Prediction folder initialization failed.")

if __name__ == "__main__":
    run_yolov8_pipeline()
