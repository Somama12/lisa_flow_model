from models.realnvp import RealNVP
import torch

model = RealNVP()
x = torch.randn(4, 11)
z, logdet = model(x)
x_inv = model.inverse(z)
print("Output shape:", z.shape)
print("Inverse shape:", x_inv.shape)
