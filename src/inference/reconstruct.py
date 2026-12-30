import torch
from src.models.autoencoder import Autoencoder
from src.data.dataset import MetalNutDataset
from PIL import Image
import torch.nn.functional as F  
import matplotlib.pyplot as plt

model = Autoencoder()
model.load_state_dict(torch.load("models/autoencoder_30.pth"))
model.eval()
print("Model loaded")

data = MetalNutDataset("data/raw/metal_nut/test/scratch", train=False)
image = data[0]
batch = image.unsqueeze(0)

with torch.no_grad():
    output = model(batch)

print(batch.shape)
print(output.shape)

original = image.permute(1, 2, 0)
rebuilt = output[0].permute(1, 2, 0)

difference = (original - rebuilt).abs().mean(dim=2)

Mask = Image.open("data/raw/metal_nut/ground_truth/scratch/000_mask.png")

small = difference.unsqueeze(0).unsqueeze(0)
blurred = F.avg_pool2d(small, kernel_size=11, stride=1, padding=5)
blurred = blurred[0, 0]

plt.figure(figsize=(14, 7))

plt.subplot(1, 4, 1)
plt.imshow(original)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(rebuilt)
plt.title("Model")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(blurred, cmap="hot")
plt.title("blurred")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(Mask, cmap="gray")
plt.title("Mask")
plt.axis("off")

plt.show()