# MS-HRNet: Multi-Spectral High-Resolution Network for Building Extraction

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation of **"Multispectral Attention Fusion Network for High-Resolution Building Extraction from Remote Sensing Imagery"**.

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
---

## 🎯 Overview

MS-HRNet is a deep learning architecture specifically designed for building extraction from high-resolution multispectral remote sensing imagery. It addresses key limitations in existing methods through:

1. **Spectral-Spatial Attention Fusion (SSAF) Module**: Adaptively learns band importance, models inter-band interactions, and captures multi-scale spatial contexts
2. **Composite Loss Function**: Simultaneously optimizes regional accuracy, mitigates class imbalance, and enhances boundary quality

### Performance Highlights

| Metric | Score |
|--------|-------|
| IoU | **91.48%** |
| Precision | **96.00%** |
| F1-Score | **95.50%** |
| Boundary IoU | **61.53%** |

*With only 0.5% additional parameters compared to baseline HRNet*

---

## ✨ Key Features

- **Multi-spectral Support**: Native support for 4-band imagery (RGB + NIR)
- **Attention Mechanisms**: 
  - Temperature-adjustable Softmax spectral attention
  - Multi-scale spatial attention with dilated convolutions
  - Dynamic gated residual connections
- **Advanced Training**:
  - Composite loss (BCE + Dice + Focal + Boundary)
  - Cosine annealing with warmup
  - Comprehensive data augmentation
- **Evaluation Tools**:
  - Batch evaluation with statistical significance testing
  - Automatic visualization generation
  - LaTeX table export for papers

---

## 🛠️ Installation

### Prerequisites

- Python 3.10+
- CUDA 12.6+ (for GPU support)
- 16GB+ RAM recommended

### Environment Setup

```bash
# Clone the repository
git clone https://github.com/Aluminogenese/MS-HRNet.git
cd MS-HRNet

# Create conda environment
conda env create -f environment.yaml
conda activate dlseg

# Or use pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Dependencies

Main dependencies:
- PyTorch 2.8.0
- torchvision 0.23.0
- rasterio 1.4.3
- tifffile 2025.2.18
- matplotlib 3.10.6
- pandas 2.3.3
- tqdm 4.67.1

---

## 📊 Dataset Preparation

### 1. Organize Your Data

```
your_dataset/
├── train/
│   ├── images/      # Input images (.tif, .tiff, .png)
│   └── labels/      # Ground truth masks
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 2. Dataset Requirements

- **Input Images**: 4-band multispectral (RGBN) or 3-band RGB
- **Labels**: Binary masks (building=1, background=0)
- **Format**: GeoTIFF (.tif), TIFF (.tiff), or PNG (.png)
- **Resolution**: Any (we crop to 512×512 during training)

---

## 🚀 Training

### Quick Start

```bash
# Train MS-HRNet with 4-band data
python train.py \
    --train-img /path/to/train/images \
    --train-mask /path/to/train/labels \
    --val-img /path/to/val/images \
    --val-mask /path/to/val/labels \
    --model ms_hrnet \
    --in-ch 4 \
    --epochs 400 \
    --batch-size 4 \
    --learning-rate 1e-3
```

### Training Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `ms_hrnet` | Model architecture (unet, hrnet, ms_hrnet, etc.) |
| `--in-ch` | 4 | Input channels (3 for RGB, 4 for RGBN) |
| `--epochs` | 400 | Training epochs |
| `--batch-size` | 4 | Batch size |
| `--learning-rate` | 1e-3 | Initial learning rate |
| `--loss-weights` | `combined` | Loss configuration (bce, dice, focal, combined) |
| `--warmup-epochs` | 5 | Warmup epochs |

### Advanced: Ablation Experiments

```bash
# Run all ablation experiments automatically
bash run_ablation.sh

# Or run specific experiments
bash run_ablation.sh --exp exp1  # SSAF module validation
bash run_ablation.sh --exp exp2  # Loss function validation
```
---

## 📈 Evaluation

### Comprehensive Evaluation

```bash
python evaluate.py \
    --model checkpoints/checkpoints.pth \
    --model-type ms_hrnet \
    --img-dir /path/to/test/images \
    --gt-dir /path/to/test/labels \
    --output-dir evaluation_results \
    --visualize
```
---

## 🔮 Inference

```bash
python predict.py \
    --model checkpoints/checkpoints.pth \
    --model-type ms_hrnet \
    --input /path/to/image.tif \
    --output prediction.png \
    --threshold 0.5
```
---

## 📁 Project Structure

```
MS-HRNet/
├── models/                    # Model implementations
│   ├── ms_hrnet.py           # MS-HRNet (proposed)
│   ├── hrnet.py              # HRNet baseline
│   ├── unet.py               # UNet
│   ├── deeplabv3plus.py      # DeepLabV3+
│   └── ...
├── utils/                     # Utilities
│   ├── dataset.py            # Dataset and augmentation
│   └── data_vis.py           # Visualization tools
├── train.py                   # Training script
├── predict.py                 # Inference script
├── evaluate.py               # Model evaluation
└── README.md                  # This file
```
---
**Note**: This is research code. While we strive for correctness and reproducibility, please report any issues you encounter.
