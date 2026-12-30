import torch
from torch import nn
from torch.utils.data import DataLoader
from src.data.dataset import MetalNutDataset
from src.models.autoencoder import Autoencoder

if __name__ == "__main__":
    # Ek baar wali tayyari
    data = MetalNutDataset("data/raw/metal_nut/train/good", train=True)
    loader = DataLoader(data, batch_size=8, shuffle=True)
    model = Autoencoder()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(30):                  # poori kitaab 5 baar
        total_loss = 0

        for images in loader:               # ek-ek batch
            output = model(images)          # model ne photo banayi
            loss = loss_fn(output, images)  # galti naapi

            optimizer.zero_grad()           # purana hisaab saaf
            loss.backward()                 # galti ki wajah
            optimizer.step()                # sudhaar

            total_loss += loss.item()

        average = total_loss / len(loader)  # 28 batches ka average
        print(f"Epoch {epoch + 1}: {average:.4f}")

    torch.save(model.state_dict(), "models/autoencoder_30.pth")
    print("Model saved")