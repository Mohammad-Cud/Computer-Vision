# BCS407 — Campus Printing & Stationery Station Detection

Computer Vision Object Detection project for **BCS407 — Artificial Intelligence** (Canadian University Dubai). An end-to-end YOLOv8 pipeline that detects **Printer**, **Notice Board**, and **Paper Shredder** in campus academic buildings.

## Project Overview

| | |
|---|---|
| **Theme** | Campus Printing & Stationery Station Detection |
| **Classes** | Printer, Notice Board, Paper Shredder |
| **Model** | YOLOv8n (Ultralytics) |
| **Dataset size** | 1,285 images (1,119 train / 111 valid / 55 test) |
| **Training platform** | Kaggle Notebook, Tesla T4 GPU |
| **Training time** | ~20 minutes (100 epochs, early stopping) |

## Results

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **All (overall)** | 0.939 | 0.954 | 0.973 | 0.863 |
| Printer | 1.000 | 0.863 | 0.930 | 0.603 |
| Notice Board | 0.978 | 1.000 | 0.995 | 0.995 |
| Paper Shredder | 0.840 | 1.000 | 0.995 | 0.992 |

## Dataset Sources

Three publicly available, pre-annotated datasets were sourced from Roboflow Universe, one per target class, under the assignment's Section 2 provision allowing a suitable pre-existing dataset aligned with the chosen theme.

| Class | Source | License |
|---|---|---|
| Printer | seow-weng-yann/printer-6llkn (v1) | CC BY 4.0 |
| Notice Board | yousefs-workspace-obdrs/notice-board-wwul7 (v1) | CC BY 4.0 |
| Paper Shredder | yousefs-workspace-obdrs/paper-shredder (v1) | CC BY 4.0 |

All datasets were reviewed prior to use to confirm the absence of identifiable faces, license plates, or personal data.

## Repository Structure

```
bcs407-printing-stationery-detection/
├── README.md
├── requirements.txt
├── data.yaml                 # Unified dataset config (3 classes)
├── merge_dataset.py          # Merges 3 source datasets, remaps class IDs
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

### 1. Merge datasets and remap class IDs

Download the three datasets from Roboflow Universe (see links above), then:

```bash
python merge_dataset.py
```

This produces `merged_dataset/` with unified train/valid/test splits and `data.yaml`.

### 2. Train

```bash
python train.py
```

Trains YOLOv8n for 100 epochs (early stopping patience = 20) on the merged dataset. Weights are saved to `bcs407_run/printing_stationery_yolov8/weights/best.pt`.

### 3. Evaluate

```bash
python evaluate.py
```

Prints Precision, Recall, mAP@0.5, mAP@0.5:0.95, and F1 (overall + per class), and saves the confusion matrix.

### 4. Run inference (live demo)

```bash
python detect.py --image path/to/image.jpg
```

Loads the trained model and runs detection on a single image, printing detected classes with confidence scores and saving an annotated output image. This is the script used for the assignment's live inference verification requirement.

## Model Choice

YOLOv8n was selected over Faster R-CNN, SSD, and RetinaNet because:

- **Real-time inference** (2–7ms/image), required for the live demo
- **Small footprint** (~3M parameters), trainable in ~20 minutes on a free-tier GPU
- **Mature first-party tooling** (Ultralytics) for metrics and confusion matrix generation

## Ethics

This project uses only publicly licensed (CC BY 4.0) datasets containing office equipment — no people, faces, license plates, or personal data are present in any training, validation, or test image.

## License

Code in this repository is provided for academic coursework purposes. Dataset licenses (CC BY 4.0) apply to the underlying images as noted above.
