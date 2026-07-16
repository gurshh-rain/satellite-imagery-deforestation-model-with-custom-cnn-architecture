# Multi-Temporal Land Cover Classification and Deforestation Detection from Satellite Imagery via Convolutional Neural Networks

A convolutional neural network trained on EuroSAT land-use imagery, then applied to real-world GeoTIFF satellite scenes across two time points to automatically detect land-cover change consistent with deforestation.

## Abstract

This project trains a custom CNN to classify Sentinel-2 satellite image patches into 10 land-use/land-cover categories (e.g. Forest, AnnualCrop, Residential, Industrial, SeaLake) using the EuroSAT benchmark dataset. The trained classifier is then repurposed as a change-detection tool: a larger GeoTIFF satellite image is tiled into fixed-size patches, classified at two different time points, and patches whose predicted class transitions from `Forest` to a non-forest, human-associated class (e.g. `AnnualCrop`, `Pasture`, `Industrial`, `Residential`) are flagged and visualized as candidate deforestation events.

## Dataset

- **Training/validation/test:** [EuroSAT](https://github.com/phelber/EuroSAT) (RGB variant), downloaded automatically via `kagglehub` (`apollo2506/eurosat-dataset`)
  - 10 classes, ~27,000 labeled 64×64 Sentinel-2 image patches
  - Split 81% train / 9% validation / 10% test (stratified by class)
- **Change detection input:** User-supplied GeoTIFF satellite imagery (two acquisitions of the same area at different times), read and tiled via `rasterio`

## Requirements

```
torch
torchvision
matplotlib
numpy
scikit-learn
kagglehub
tqdm
torchmetrics
mlxtend
rasterio
```

Install with:
```bash
pip install torch torchvision matplotlib numpy scikit-learn kagglehub tqdm torchmetrics mlxtend rasterio
```

A CUDA-capable GPU is strongly recommended for training (the notebook auto-detects and falls back to CPU otherwise). A Kaggle account/API token is required for `kagglehub` to download the EuroSAT dataset.

## Method

### 1. Data Preparation
- Downloads EuroSAT via `kagglehub`, resizes images to 64×64, applies random horizontal/vertical flips as augmentation.
- Stratified train/validation/test split (81/9/10) to preserve class balance.

### 2. Model Architecture — `SatelliteDetectionModel`
A 3-block convolutional network:
- 3× `[Conv2d → BatchNorm2d → ReLU → MaxPool2d]` blocks with doubling channel width (128 → 256 → 512 hidden units)
- Global average pooling + linear classifier head
- Trained with `CrossEntropyLoss` and `Adam` (lr = 5e-5, weight decay = 1e-4) for 19 epochs

### 3. Evaluation
- Per-epoch train/validation loss and accuracy curves
- Held-out test set: classification report (precision/recall/F1 per class) and confusion matrix (`torchmetrics` + `mlxtend`)
- Qualitative predictions on random test samples with correct/incorrect color-coded titles

### 4. Model Persistence
- Trained weights saved to `models/satellite_computer_vision_test_final.pth` and reloaded via `state_dict`

### 5. Real-World Application — Temporal Change Detection
- Splits full-resolution GeoTIFF scenes into non-overlapping 64×64 patches (`rasterio` windowed reads), discarding incomplete edge patches
- Runs the trained classifier on patches from two time points of the same region
- Reclassifies `SeaLake` predictions as `Forest` for the change-detection step (domain-specific correction)
- Flags any patch whose class changes from `Forest` to `AnnualCrop`, `Pasture`, `Industrial`, or `Residential` as a deforestation candidate
- Visualizes flagged patches side-by-side (baseline vs. current) as an image grid

## Results

| Metric | Value |
|---|---|
| Final train accuracy | 91.07% |
| Final validation accuracy | 92.85% |
| Test accuracy | 93.64% |
| Test loss | 0.19 |

Per-class precision/recall/F1 is available via the classification report and confusion matrix cells.

## Usage

1. Ensure a Kaggle API token is configured for `kagglehub` (or manually place the EuroSAT dataset under `data/eurosat-dataset/EuroSAT`).
2. Run the notebook top to bottom to train and evaluate the classifier.
3. For change detection: supply two GeoTIFF images of the same area at different times, update the `split_geotiff_patches` calls and `patch_dataloader_1` / `patch_dataloader_2` construction with your file paths, then run the remaining cells to generate deforestation-candidate visualizations.

## Notes / Caveats

- **Cell 28** (`PatchDataset.__getitem__`) is truncated in the extracted source — confirm this method is complete before running the patch-based dataset.
- **Cells 29–30** reference `patch_dataloader_1` / `patch_dataloader_2` and **cell 38** references `patch_dataset_1` / `patch_dataset_2` that aren't explicitly constructed earlier in the shown cells — make sure the `PatchDataset` + `DataLoader` instantiation step for both time points is added/complete before running this section.
- The `SeaLake → Forest` relabeling step is a manual heuristic to reduce false positives from water misclassifications; revisit this if applying the pipeline to regions with genuine water-body change.
- Change detection uses only single-patch classification, not pixel-level segmentation — it flags whole 64×64 tiles, so results are coarse-grained and best used as a first-pass screening tool rather than precise boundary mapping.
- The label mapping between "Forest → non-forest" classes is a simple heuristic and doesn't account for legitimate land-use transitions unrelated to deforestation (e.g. seasonal agricultural changes).
