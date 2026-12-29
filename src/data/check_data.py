from pathlib import Path
from PIL import Image

DATASET_PATH = Path("data/raw/metal_nut")

sizes = set()
modes = set()
count = 0

for section in ["train", "test"]:
    folder = DATASET_PATH / section

    for file in folder.rglob("*.png"):
        image = Image.open(file)

        sizes.add(image.size)
        modes.add(image.mode)
        count += 1

print("Total images:", count)
print("Sizes:", sizes)
print("Modes:", modes)
