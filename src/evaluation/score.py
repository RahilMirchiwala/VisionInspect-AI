import torch
import torch.nn.functional as F
from src.models.autoencoder import Autoencoder
from src.data.dataset import MetalNutDataset

model = Autoencoder()
model.load_state_dict(torch.load("models/autoencoder_30.pth"))
model.eval()

def get_score(image):
    batch = image.unsqueeze(0)

    with torch.no_grad():
        output = model(batch)

    difference = (image - output[0]).abs().mean(dim=0)
    small = difference.unsqueeze(0).unsqueeze(0)
    blurred = F.avg_pool2d(small, kernel_size=11, stride=1, padding=5)
    return blurred.max().item()

for folder in ["good", "scratch"]:
    data = MetalNutDataset(f"data/raw/metal_nut/test/{folder}", train=False)
    scores = []

    for i in range(len(data)):
        scores.append(get_score(data[i]))

    average = sum(scores) / len(data)
    print(folder, "min:", min(scores), "avg:", average, "max:", max(scores))