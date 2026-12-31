# VisionInspect AI

Visual anomaly detection for manufactured parts, built on the `metal_nut` category of MVTec AD.

## Problem
Defective parts are rare and new defect types can appear at any time. The goal is to flag defective metal nuts using only images of good ones as the reference.

## Approach
1. Resize images to 256x256 and apply ImageNet normalisation.
2. Extract patch features with a pretrained ResNet18 (first two residual stages, 32x32 patches).
3. Store 512 randomly sampled patches from each of the 220 good training images in a memory bank.
4. For a test image, find the distance from every patch to its nearest patch in the bank.
5. The image score is the largest of these distances.

## Experiments
Average anomaly score on test images (compare within a row only):

| Method | Good | Scratch |
|---|---|---|
| Convolutional autoencoder (baseline) | 0.097 | 0.087 |
| ResNet18, every 10th patch | 3.82 | 3.79 |
| ResNet18, every 2nd patch | 3.27 | 3.45 |
| ResNet18, random 50% of patches | 2.95 | 3.34 |

The autoencoder produced large errors on edges, which hid the scratches. Heatmaps showed that fixed-step sampling left some patch columns out of the memory bank. Random sampling fixed this.

## Results

| Defect | AUROC (vs good) |
|---|---|
| Flip | 1.00 |
| Bent | 0.99 |
| Color | 0.94 |
| Scratch | 0.85 |
| Mean | 0.94 |

## Limitations
- Evaluated on one category, with only 22 good test images.
- Sampling choices were made while looking at the scratch test images, so that figure may be optimistic.
- Scratches, which are thin and small, are the hardest defect.
- No decision threshold has been chosen yet.

## How to run
Developed with Python 3.13.5 on CPU.

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Download MVTec AD and place the category at `data/raw/metal_nut/`. Then, from the project root:

```
mkdir models
python -m src.training.build_memory
python -m src.evaluation.score_features
python -m src.inference.heatmap
```

## Dataset
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), licensed CC BY-NC-SA 4.0 (non-commercial use).