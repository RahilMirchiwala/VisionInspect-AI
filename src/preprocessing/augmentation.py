from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import random

def augment(image):
  corner_color = image.getpixel(xy=(0,0))

  ran_angle = random.uniform(-10, 10)
  ran_factor = random.uniform(0.75, 1.25)

  rotated_image = image.rotate(ran_angle,fillcolor=corner_color)

  enhancer = ImageEnhance.Brightness(rotated_image)
  enhanced_image = enhancer.enhance(ran_factor)

  return enhanced_image

if __name__ == "__main__":
  image_folder = "data/raw/metal_nut/train/good"
  image_file = sorted(Path(image_folder).glob("*.png"))[0]
  image = Image.open(image_file).convert("RGB")

  plt.figure(figsize=(16, 4))

  for i in range(5):
    result = augment(image)
    plt.subplot(1, 5, i+1)
    plt.imshow(result)
    plt.axis("off")

  plt.tight_layout()
  plt.show()
 