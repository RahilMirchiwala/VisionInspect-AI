from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

image_folder = Path("data/raw/metal_nut/train/good")
image_path = sorted(image_folder.glob("*.png"))[0]

# Load RGB image
rgb_image = Image.open(image_path).convert("RGB")

# Convert to grayscale
gray_image = rgb_image.convert("L")

# Convert both into NumPy arrays
rgb_array = np.array(rgb_image)
gray_array = np.array(gray_image)

print("RGB shape:", rgb_array.shape)
print("Grayscale shape:", gray_array.shape)

# Display comparison
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(rgb_array)
plt.title("RGB Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray_array, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()