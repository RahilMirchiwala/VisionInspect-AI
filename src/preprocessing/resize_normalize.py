from PIL import Image
import numpy as np
from pathlib import Path

def preprocess(image):
  resized_image = image.resize((256,256))
  resized_image_array = np.array(resized_image)
  normalized_array = (resized_image_array / 255).astype("float32")

  return normalized_array

if __name__ == "__main__":
  image_folder = "data/raw/metal_nut/train/good"

  image_file = sorted(Path(image_folder).glob("*.png"))[0]

  image = Image.open(image_file).convert("RGB")
  result = preprocess(image)
  print("Data type:", result.dtype)
  print("Minimum pixel value:", result.min())
  print("Maximum pixel value:", result.max())
  print("Shape:", result.shape)