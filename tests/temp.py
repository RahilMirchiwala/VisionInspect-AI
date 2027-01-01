import torch
from torch import nn

loss_fn = nn.MSELoss()
a = torch.tensor([1.0, 0.5])
b = torch.tensor([1.0, 0.0])
print(loss_fn(a, b))