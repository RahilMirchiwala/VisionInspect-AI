from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

image_path = "data/raw/metal_nut/train/good"

image_file = sorted(Path(image_path).glob("*.png"))[0]

# Load image
image = Image.open(image_file).convert("RGB")

# Convert image into NumPy array
image_array = np.array(image)

print("Image dimensions:", image.size)
print("Array shape:", image_array.shape)
print("Data type:", image_array.dtype)
print("Minimum pixel value:", image_array.min())
print("Maximum pixel value:", image_array.max())

# Display image
plt.imshow(image_array)
plt.title("Normal Metal Nut")
plt.axis("off")
plt.show()