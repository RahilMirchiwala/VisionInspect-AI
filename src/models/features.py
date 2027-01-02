import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from src.data.dataset import MetalNutDataset

model = resnet18(weights=ResNet18_Weights.DEFAULT)
extractor = nn.Sequential(*list(model.children())[:6])
extractor.eval()

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def get_features(image):
    image = (image - mean) / std
    batch = image.unsqueeze(0)

    with torch.no_grad():
        features = extractor(batch)
    features = F.avg_pool2d(features, kernel_size=3, stride=1, padding=1)

    return features[0].flatten(1).T

if __name__ == "__main__":
    data = MetalNutDataset("data/raw/metal_nut/train/good", train=False)
    result = get_features(data[0])
    print(result.shape)