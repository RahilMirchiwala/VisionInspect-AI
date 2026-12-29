import torch
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from src.preprocessing.augmentation import augment
from src.preprocessing.resize_normalize import preprocess

class MetalNutDataset(Dataset):
    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.png"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image = Image.open(self.files[index]).convert("RGB")
        image = augment(image)
        array = preprocess(image)
        tensor = torch.from_numpy(array)
        return tensor.permute(2, 0, 1)

if __name__ == "__main__":
    dataset = MetalNutDataset("data/raw/metal_nut/train/good")
    print(dataset.__len__())
    sample = dataset[1]
    print(sample.shape)
    print(sample.dtype)
    loader = DataLoader(dataset, batch_size= 8, shuffle= True)
    batch = next(iter(loader))
    print(batch.shape)