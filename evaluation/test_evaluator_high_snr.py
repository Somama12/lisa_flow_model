import numpy as np
from evaluation.evaluator import evaluate_model

data = np.load("data/LISA_GB_source_high_SNR.npy")

param_names = ['Frequency', 'Log Frequency Derivative', 'Log Amplitude',
               'Sin Ecliptic Longitude', 'Cos Ecliptic Longitude',
               'Cosine Latitude', 'Cosine Inclination',
               'Sin Initial Phase', 'Cos Initial Phase',
               'Sin Polarization', 'Cos Polarization']

evaluate_model(data, "trained_realnvp_high_snr.pth", param_names, num_samples=data.shape[0])
