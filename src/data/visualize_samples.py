from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = Path("data/raw/metal_nut")

samples = [
    ("train", "good"),
    ("test", "good"),
    ("test", "bent"),
    ("test", "color"),
    ("test", "flip"),
    ("test", "scratch"),
]

fig, axes = plt.subplots(2, 3, figsize=(13, 8))

for ax, (section, category) in zip(axes.flat, samples):

    folder = DATASET_PATH / section / category

    images = sorted(folder.glob("*.png"))

    if not images:
        ax.set_title(f"{category}: No image found")
        ax.axis("off")
        continue

    image = Image.open(images[0]).convert("RGB")

    ax.imshow(image)
    ax.set_title(f"{section} - {category}")
    ax.axis("off")

plt.tight_layout()
plt.show()