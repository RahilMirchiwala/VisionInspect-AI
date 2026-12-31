import torch
from src.data.dataset import MetalNutDataset
from src.models.features import get_features
from sklearn.metrics import roc_auc_score 

bank = torch.load("models/memory_bank_4.pt")

def get_score(image):
    features = get_features(image)
    distances = torch.cdist(features, bank)
    nearest = distances.min(dim=1).values
    return nearest.max().item()

results = {} 
for folder in ["good", "scratch", "bent", "color", "flip"]:
  data = MetalNutDataset(f"data/raw/metal_nut/test/{folder}", train=False)
  scores = []

  for i in range(len(data)):
    scores.append(get_score(data[i]))
      
  results[folder] = scores

  average = sum(scores) / len(data)
  print(folder, "min:", min(scores), "avg:", average, "max:", max(scores))

for defect in ["scratch", "bent", "color", "flip"]:
  y_true = [0] * len(results["good"]) + [1] * len(results[defect])
  y_score = results["good"] + results[defect]
  print(defect, "AUROC:", roc_auc_score(y_true, y_score))