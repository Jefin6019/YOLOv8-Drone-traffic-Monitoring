# YOLOv8 Drone Traffic Monitoring

This repository contains a unified computer vision pipeline designed for vehicle tracking and traffic monitoring using drone footage. It uses **YOLOv8** to handle model initialization, custom dataset training, auto-hardware configuration, and prediction testing in a single execution script.

---

## 🚀 Key Features
* **Universal Pipeline**: Works seamlessly across Google Colab, Kaggle, and Local Environments.
* **Auto-Hardware Detection**: Dynamically switches to NVIDIA GPU acceleration (`cuda`) if present, otherwise gracefully defaults to CPU to avoid crash states.
* **Persistent Cloud Backups**: Automatically mounts Google Drive in Colab environments to back up weights and tracking results.

---

## 📁 Recommended Dataset Directory Layout
Ensure your custom drone detection dataset follows the standard Ultralytics format:

```text
dataset/
├── train/
│   ├── images/  (Drone image frames)
│   └── labels/  (YOLO annotation text files)
└── val/
    ├── images/  (Validation image frames)
    └── labels/  (Validation annotation text files)
```

Create a `data.yaml` config file inside your workspace directory:
```yaml
path: /content/drive/MyDrive/YOLOv8_Project  # Base project directory path
train: train/images
val: val/images

nc: 4 # Number of custom traffic classes
names: ['car', 'bus', 'truck', 'motorbike']
```

---

## 🛠️ Setup & Execution Guide

### 1. Installation
Install the necessary processing libraries using pip:

```bash
pip install -r requirements.txt
```
### 2. Running in Google Colab (Recommended)
1. Open a fresh notebook session.
2. Change your computing backend via: **Runtime** -> **Change runtime type** -> select **T4 GPU**.
3. Upload your dataset and video files into your Google Drive folder.
4. Set your custom path via `DRIVE_BASE_DIR` at the top of `train_predict_pipeline.py` and run the script.

### 3. Pipeline Output Checkpoints
Once execution reaches completion, your assets are saved locally and mirrored back to your persistent storage paths:
* **Custom Model Weights**: Saved at `./outputs/best.pt`
* **Visual Trajectory Tracking Results**: Saved at `./outputs/predict_results/`
*
---

## 📊 Model Output Gallery
Here are the actual detection results from the trained YOLOv8 drone monitoring model:

<p align="center">
  <img src="output_1.jpeg" width="31%" alt="Drone Monitoring Output 1">
  <img src="output_2.jpeg" width="31%" alt="Drone Monitoring Output 2">
  <img src="output_3.jpeg" width="31%" alt="Drone Monitoring Output 3">
</p>

*The model successfully maps out bounding boxes, handles complex vehicle categorization, and displays real-time confidence tracking calculations.*
