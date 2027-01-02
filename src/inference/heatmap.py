import torch
import matplotlib.pyplot as plt
from PIL import Image
from src.data.dataset import MetalNutDataset
from src.models.features import get_features

if __name__ == "__main__":
    bank = torch.load("models/memory_bank_5.pt")

    # pehli scratch photo (000.png), bina augmentation
    data = MetalNutDataset("data/raw/metal_nut/test/scratch", train=False)
    image = data[0]

    # har tukde ki sabse kareeb album tukde se doori
    features = get_features(image)
    nearest = torch.cdist(features, bank).min(dim=1).values

    # 1024 dooriyan wapas 32x32 grid mein
    grid = nearest.reshape(32, 32)

    mask = Image.open("data/raw/metal_nut/ground_truth/scratch/000_mask.png")

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image.permute(1, 2, 0))
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(grid, cmap="hot", interpolation="bilinear")
    plt.title("Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(mask, cmap="gray")
    plt.title("Mask")
    plt.axis("off")

    plt.show()