# BCS407 — Campus Book, Chair & Monitor Detection

Computer Vision Object Detection project for **BCS407 — Artificial Intelligence** (Canadian University Dubai). An end-to-end YOLOv8 pipeline that detects **Book**, **Chair**, and **Monitor** in campus academic buildings.

## Project Overview

| | |
|---|---|
| **Theme** | Campus Book, Chair & Monitor Detection |
| **Classes** | Book, Chair, Monitor |
| **Model** | YOLOv8n (Ultralytics) |
| **Dataset size** | 538 images (377 train / 108 valid / 53 test) |
| **Training platform** | Kaggle Notebook, Tesla T4 GPU |
| **Training time** | ~6.4 minutes (100 max epochs, early stopping — concluded at epoch 70, best checkpoint at epoch 50) |

## Results

Evaluated on the held-out validation split (108 images, 560 object instances):

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **All (overall)** | 0.891 | 0.835 | 0.901 | 0.763 |
| Book | 0.941 | 0.708 | 0.855 | 0.620 |
| Chair | 0.916 | 0.905 | 0.945 | 0.858 |
| Monitor | 0.817 | 0.892 | 0.902 | 0.812 |

Book records the lowest recall and mAP@0.5:0.95 of the three classes, likely due to greater visual variability (size, thickness, spine colour, orientation) and a tendency to appear tightly clustered on shelves or desks — see the full report (Section 6: Discussion) for detail.

## Dataset

All 538 images were **collected independently by the project group** on campus, across different rooms, distances, angles, and lighting conditions — this is a custom dataset, not a pre-existing one.

Images were annotated using Roboflow, hosted under a group collaborator's account in order to access free annotation credits. Roboflow's platform automatically publishes projects under its default Universe / CC BY 4.0 licensing terms unless manually set to private; this default publication behaviour is unrelated to the origin of the images themselves, which were captured by the project team specifically for this assignment.

| Class | Annotations |
|---|---|
| Book | 1,705 |
| Monitor | 681 |
| Chair | 222 |
| **Total** | **2,608** |

## Repository Structure

```
bcs407-book-chair-monitor-detection/
├── README.md
├── requirements.txt
├── data.yaml                 # Dataset config (3 classes)
├── train.py                  # YOLOv8n training script
├── evaluate.py                # Evaluation: P/R/mAP/F1 + confusion matrix
├── detect.py                  # Standalone inference script for the live demo
└── notebooks/
    └── BCS407_YOLOv8_Pipeline_Final.ipynb   # Full annotated Kaggle notebook
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train

```bash
python train.py
```

Trains YOLOv8n for up to 100 epochs (early stopping patience = 20) on the custom dataset. Source images (originally Apple HEIC format) were converted to JPEG prior to training, enabling dataset caching and reducing per-epoch training time. Weights are saved to `bcs407_run/book_chair_monitor_yolov8/weights/best.pt`.

### 2. Evaluate

```bash
python evaluate.py
```

Prints Precision, Recall, mAP@0.5, mAP@0.5:0.95, and F1 (overall + per class), and saves the per-class confusion matrix.

### 3. Run inference (live demo)

```bash
python detect.py --image path/to/image.jpg
```

Loads the trained model and runs detection on a single image, printing detected classes with confidence scores and saving an annotated output image. This is the script used for the assignment's live inference verification requirement.

## Model Choice

YOLOv8n was selected over Faster R-CNN, SSD, and RetinaNet because:

- **Real-time inference**, required for the live demo
- **Small footprint** (~3M parameters), trainable quickly on a free-tier GPU
- **Accuracy competitive** with the alternatives on a small, domain-specific, fixed-object dataset
- **Mature first-party tooling** (Ultralytics) for metrics and confusion matrix generation

## Ethics

This project's ethical reflection follows four principles commonly emphasised in the AI ethics literature (data provenance and consent, privacy, accountability, and ongoing model reliability), each grounded in concrete decisions made during dataset and model development. See the full report (Section 7) for detail.

## License

Code in this repository is provided for academic coursework purposes. Dataset images were collected by the project group specifically for this assignment.
