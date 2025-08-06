# eval/evaluator.py

import torch
import numpy as np
from scipy.stats import entropy
from sklearn.preprocessing import StandardScaler
import corner
import matplotlib.pyplot as plt
import pandas as pd

from models.realnvp import RealNVP
from preprocessing.lisa_preprocessor import preprocess_data


def load_model(model_path, input_dim, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RealNVP(dim=input_dim, hidden_dim=256).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device


def sample_from_model(model, num_samples, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        z = torch.randn(num_samples, model.dim_a + model.dim_b).to(device)
        samples = model.inverse(z)
    return samples.cpu().numpy()


def compute_kl_divergence(original, generated, bins='auto', epsilon=1e-10):
    hist_orig, bin_edges = np.histogram(original, bins=bins, density=True)
    hist_gen, _ = np.histogram(generated, bins=bin_edges, density=True)
    hist_orig = hist_orig + epsilon
    hist_gen = hist_gen + epsilon
    return entropy(hist_orig, hist_gen)


def inverse_transform_samples(samples_scaled, scaler, raw_data):
    samples_raw = scaler.inverse_transform(samples_scaled)
    generated_params = np.zeros_like(raw_data)
    # Map transformed features back to original:
    generated_params[:, :3] = samples_raw[:, :3]
    generated_params[:, 3] = np.arctan2(samples_raw[:, 3], samples_raw[:, 4])      # Ecliptic longitude
    generated_params[:, 4] = samples_raw[:, 5]                                   # Cosine Latitude
    generated_params[:, 5] = samples_raw[:, 6]                                   # Cosine Inclination
    generated_params[:, 6] = np.arctan2(samples_raw[:, 7], samples_raw[:, 8])      # Initial Phase
    generated_params[:, 7] = np.arctan2(samples_raw[:, 9], samples_raw[:, 10])     # Polarization
    return generated_params


def plot_corner(original_scaled, generated_scaled, param_names, title):
    df_orig = pd.DataFrame(original_scaled, columns=param_names)
    df_gen = pd.DataFrame(generated_scaled, columns=param_names)

    fig = corner.corner(
        df_orig.values,
        labels=param_names,
        color='blue',
        alpha=0.5,
        plot_datapoints=True,
        plot_density=True,
        plot_contours=True,
        fill_contours=False,
        show_titles=True,
        title_kwargs={"fontsize": 12},
        levels=[0.68, 0.95]
    )
    corner.corner(
        df_gen.values,
        color='orange',
        alpha=0.5,
        plot_datapoints=True,
        plot_density=True,
        plot_contours=True,
        fill_contours=False,
        fig=fig,
        levels=[0.68, 0.95]
    )
    plt.suptitle(title, fontsize=16, y=1.02)
    plt.show()


def evaluate_model(data, model_path, param_names, epochs=100, num_samples=None):
    # Preprocess data
    X, scaler, raw_data = preprocess_data(data)
    input_dim = X.shape[1]

    # Load model
    model, device = load_model(model_path, input_dim)

    if num_samples is None:
        num_samples = len(X)

    # Sample from model
    generated_samples_scaled = sample_from_model(model, num_samples, device)

    # Compute KL divergence for each param (scaled space)
    kl_scaled = []
    for i, p in enumerate(param_names):
        kl = compute_kl_divergence(X[:, i].numpy(), generated_samples_scaled[:, i])
        kl_scaled.append(kl)
        print(f"KL Divergence ({p}): {kl:.4f}")
    print(f"Average KL Divergence (scaled): {np.mean(kl_scaled):.4f}")

    # Inverse transform to original parameter space
    generated_params_raw = inverse_transform_samples(generated_samples_scaled, scaler, raw_data)

    # Compute KL divergence for original params
    original_param_names = ['Frequency', 'Log Frequency Derivative', 'Log Amplitude',
                            'Ecliptic Longitude', 'Cosine Latitude', 'Cosine Inclination',
                            'Initial Phase', 'Polarization']
    kl_raw = []
    for i, p in enumerate(original_param_names):
        kl = compute_kl_divergence(raw_data[:, i], generated_params_raw[:, i])
        kl_raw.append(kl)
        print(f"KL Divergence (Original) ({p}): {kl:.4f}")
    print(f"Average KL Divergence (Original): {np.mean(kl_raw):.4f}")

    # Plot corner overlay
    plot_corner(X.numpy(), generated_samples_scaled, param_names, "Overlay Corner Plot (Scaled Data)")

    return model, scaler, generated_samples_scaled, generated_params_raw
