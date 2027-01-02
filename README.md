# VisionInspect AI

Visual anomaly detection for manufactured parts, built on the `metal_nut` category of MVTec AD.

## Problem
Defective parts are rare and new defect types can appear at any time. The goal is to flag defective metal nuts using only images of good ones as the reference.

## Approach
1. Resize images to 256x256 and apply ImageNet normalisation.
2. Extract patch features with a pretrained ResNet18 (first two residual stages, 32x32 patches).
3. Average each feature with its 3x3 neighbourhood.
4. Store 512 randomly sampled patches from each of the first 200 good training images in a memory bank.
5. For a test image, find the distance from every patch to its nearest patch in the bank. The largest distance is the image score.
6. Flag the image as defective if the score is above 1.466, the highest score among the 20 held-out good training images.

## Experiments
Average score on test images (compare within a row only):

| Method | Good | Scratch |
|---|---|---|
| Convolutional autoencoder (baseline) | 0.097 | 0.087 |
| ResNet18, every 10th patch | 3.82 | 3.79 |
| ResNet18, every 2nd patch | 3.27 | 3.45 |
| ResNet18, random 50% of patches | 2.95 | 3.34 |
| + 3x3 feature smoothing | 1.33 | 1.72 |

- The autoencoder produced large errors on edges, which hid the scratches.
- Heatmaps showed that fixed-step sampling left some patch columns out of the memory bank. Random sampling fixed this.
- Feature smoothing raised scratch AUROC from 0.85 to 0.98.

The first four rows used all 220 training images; the last used 200.

## Results

| Defect | AUROC (vs good) | Detected at threshold |
|---|---|---|
| Flip | 1.00 | 23 / 23 |
| Bent | 1.00 | 25 / 25 |
| Color | 0.99 | 21 / 22 |
| Scratch | 0.98 | 21 / 23 |
| Overall | 0.99 (mean) | 90 / 93 (97% recall) |

False alarms: 2 of 22 good test images.

## Limitations
- Evaluated on one category, with only 22 good test images.
- Design choices were made while looking at test results, so the figures may be optimistic.
- The threshold comes from only 20 images.
- The API does not check that the photo shows a metal nut. Results for other objects are meaningless.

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
python -m src.evaluation.threshold
python -m uvicorn backend.api.main:app --reload
```

## Web app and API
![Web app](docs/webapp.png)
Open `http://127.0.0.1:8000/app` to upload a photo and see the result with its heatmap.

| Route | Method | Returns |
|---|---|---|
| `/predict` | POST | Score, threshold and `OK` / `Defective` |
| `/heatmap` | POST | PNG of the input with the heatmap overlaid |

Invalid image files are rejected with a `400` error.

![Scratch heatmap](docs/heatmap.png)

## Dataset
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), licensed CC BY-NC-SA 4.0 (non-commercial use).