import torch
from src.data.dataset import MetalNutDataset
from src.models.features import get_features

bank = torch.load("models/memory_bank_3.pt")

def get_score(image):
    features = get_features(image)
    distances = torch.cdist(features, bank)
    nearest = distances.min(dim=1).values
    return nearest.max().item()

for folder in ["good", "scratch"]:
  data = MetalNutDataset(f"data/raw/metal_nut/test/{folder}", train=False)
  scores = []

  for i in range(len(data)):
    scores.append(get_score(data[i]))

  average = sum(scores) / len(data)
  print(folder, "min:", min(scores), "avg:", average, "max:", max(scores))