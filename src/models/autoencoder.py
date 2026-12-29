import torch
from torch import nn

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
                    nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    )
        self.decoder = nn.Sequential(
                    nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.Sigmoid(),
                  )

    def forward(self, x):
      summary = self.encoder(x)
      output = self.decoder(summary)
      return output

if __name__ == "__main__":
  model = Autoencoder()
  x = torch.randn(1, 3, 256, 256)
  print(model(x).shape)