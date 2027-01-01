import torch
from src.data.dataset import MetalNutDataset
from src.models.features import get_features

bank = torch.load("models/memory_bank_4.pt")

def get_score(image):
  features = get_features(image)
  distances = torch.cdist(features, bank)
  nearest = distances.min(dim=1).values
  return nearest.max().item()

def get_grid(image):
  features = get_features(image)
  distances = torch.cdist(features, bank)
  nearest = distances.min(dim=1).values
  return nearest.reshape(32, 32)

if __name__ == "__main__":
  data = MetalNutDataset("data/raw/metal_nut/train/good", train=False)
  scores = []

  # aakhri 20 photos (200-219), jo bank mein nahi hain
  for i in range(len(data) - 20, len(data)):
    scores.append(get_score(data[i]))

  print("min:", min(scores))
  print("avg:", sum(scores) / len(scores))
  print("max (threshold):", max(scores))

  threshold = max(scores)

  for folder in ["good", "scratch", "bent", "color", "flip"]:
    test = MetalNutDataset(f"data/raw/metal_nut/test/{folder}", train=False)
    flagged = 0

    for i in range(len(test)):
      if get_score(test[i]) > threshold:
        flagged += 1

    print(folder, flagged, "/", len(test))