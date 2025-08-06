import numpy as np
from preprocessing.lisa_preprocessor import preprocess_data

# Dummy test data with 8 features, 10 samples
data = np.random.rand(10, 8)
data[:, 1] *= 1e-10  # Make small values for f_dot
data[:, 2] *= 1e-20  # Make small values for A
data[:, 3:] *= 2 * np.pi  # Simulate angle-based parameters

X, scaler, raw = preprocess_data(data)
print("Transformed shape:", X.shape)
print("Raw shape:", raw.shape)
