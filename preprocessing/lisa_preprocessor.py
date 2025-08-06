# preprocessing/lisa_preprocessor.py

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

def preprocess_data(data):
    """
    Preprocess LISA data with log-transform and periodic parameter handling.
    
    Input shape: (N, 8)
    Output shape: (N, 11)
    """
    data = data.copy()

    if np.any(np.isnan(data)) or np.any(np.isinf(data)):
        raise ValueError("Input data contains NaN or Inf values")

    # Log-transform columns 1 and 2 (frequency derivative and amplitude)
    data[:, 1] = np.log10(np.abs(data[:, 1]) + 1e-20)
    data[:, 2] = np.log10(np.abs(data[:, 2]) + 1e-20)

    # Convert angular parameters to sin/cos
    data_transformed = np.concatenate([
        data[:, :3],  # Frequency, log(f_dot), log(A)
        np.sin(data[:, 3:4]), np.cos(data[:, 3:4]),  # Ecliptic longitude
        data[:, 4:5],                                 # Cosine latitude
        data[:, 5:6],                                 # Cosine inclination
        np.sin(data[:, 6:7]), np.cos(data[:, 6:7]),  # Initial phase
        np.sin(data[:, 7:8]), np.cos(data[:, 7:8])   # Polarization
    ], axis=1)

    # Remove invalid rows
    if np.any(np.isnan(data_transformed)) or np.any(np.isinf(data_transformed)):
        valid_rows = ~np.any(np.isnan(data_transformed) | np.isinf(data_transformed), axis=1)
        print(f"Removed {len(valid_rows) - np.sum(valid_rows)} invalid rows")
        data_transformed = data_transformed[valid_rows]
        data = data[valid_rows]  # Keep only matching raw rows

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_transformed)

    return torch.tensor(data_scaled, dtype=torch.float32), scaler, data
