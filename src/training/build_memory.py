import torch
from src.data.dataset import MetalNutDataset
from src.models.features import get_features

if __name__ == "__main__":
    data = MetalNutDataset("data/raw/metal_nut/train/good", train=False)
    bank = []

    torch.manual_seed(0)

    for i in range(len(data)-20):
        features = get_features(data[i])
        index = torch.randperm(1024)[:512]
        bank.append(features[index])

    bank = torch.cat(bank)
    print(bank.shape)
    torch.save(bank, "models/memory_bank_5.pt")

    