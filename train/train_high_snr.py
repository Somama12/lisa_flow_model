import numpy as np
from train.trainer import train_model

if __name__ == "__main__":
    data = np.load("data/LISA_GB_source_high_SNR.npy")
    model, scaler = train_model(data, epochs=30, learning_rate=1e-4)

    # Save the model weights with a different name
    import torch
    torch.save(model.state_dict(), "trained_realnvp_high_snr.pth")
    print("Training on High SNR data completed and model saved.")