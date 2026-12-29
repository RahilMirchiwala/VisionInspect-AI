import torch
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from src.preprocessing.augmentation import augment
from src.preprocessing.resize_normalize import preprocess

class MetalNutDataset(Dataset):
    def __init__(self, folder, train = False):
        self.files = sorted(Path(folder).glob("*.png"))
        self.train = train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image = Image.open(self.files[index]).convert("RGB")
        if self.train:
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
    train_data = MetalNutDataset("data/raw/metal_nut/train/good", train=True)
    check_data = MetalNutDataset("data/raw/metal_nut/train/good", train= False)

    print(torch.equal(train_data[0], train_data[0]))
    print(torch.equal(check_data[0],check_data[0]))