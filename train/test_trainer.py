import numpy as np
from train.trainer import train_model

# Dummy data (1000 samples, 8D)
data = np.random.rand(1000, 8)
data[:, 1] *= 1e-10
data[:, 2] *= 1e-20
data[:, 3:] *= 2 * np.pi

model, scaler = train_model(data, epochs=30, batch_size=64)
