"""
data.py
-------
Generates a synthetic but physically-plausible daily weather time series
with 5 variables: T (temperature), u, v (wind components), q (specific
humidity), z (geopotential height). Then builds sliding 7-day windows
for next-day temperature prediction.

Why synthetic data? This environment has no internet access, so we can't
download ERA5 / NOAA data. The generator below encodes realistic structure
(seasonal cycles, autocorrelated noise, physical coupling between
variables) so the LSTM has real patterns to learn -- swap this module out
for a real data loader later without touching model.py or train.py.
"""

import numpy as np


def _ar1_noise(n, phi, sigma, rng):
    """Autocorrelated (AR1) noise: x_t = phi * x_{t-1} + eps_t."""
    x = np.zeros(n)
    eps = rng.normal(0, sigma, n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def generate_weather(n_days=3650, seed=0):
    """Generate n_days of daily (T, u, v, q, z). Returns dict of arrays."""
    rng = np.random.default_rng(seed)
    day_of_year = np.arange(n_days) % 365

    # --- Temperature: seasonal cycle + AR(1) persistence + slow warming trend
    T_seasonal = 15 + 12 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    T = np.zeros(n_days)
    innov = rng.normal(0, 1.5, n_days)
    T[0] = T_seasonal[0]
    for t in range(1, n_days):
        T[t] = T_seasonal[t] + 0.7 * (T[t - 1] - T_seasonal[t - 1]) + innov[t]
    T += np.linspace(0, 0.5, n_days)  # slight long-term warming trend

    # --- Geopotential height z: seasonal cycle + noise, weakly coupled to
    #     the temperature anomaly (warm anomalies -> higher heights), like
    #     mid-latitude 500hPa height / temperature relationships.
    z_seasonal = 5500 + 150 * np.sin(2 * np.pi * (day_of_year - 60) / 365)
    z = z_seasonal + rng.normal(0, 40, n_days) + 5 * (T - T_seasonal)

    # --- Specific humidity q: strongly tied to temperature (warmer air
    #     holds more moisture), plus noise, clipped at 0.
    q = 4 + 6 * np.clip((T + 5) / 30, 0, None) + rng.normal(0, 0.5, n_days)
    q = np.clip(q, 0, None)

    # --- Wind components u, v: seasonal mean + autocorrelated turbulence.
    u = 3 * np.sin(2 * np.pi * day_of_year / 365) + _ar1_noise(n_days, 0.5, 2.0, rng)
    v = 1 * np.cos(2 * np.pi * day_of_year / 365) + _ar1_noise(n_days, 0.5, 2.0, rng)

    return {"T": T, "u": u, "v": v, "q": q, "z": z}


def build_windows(data, window=7):
    """
    Build sliding windows.
    X[i] = features for days [i, i+window)   shape (window, 5)
    y[i] = T on day i+window (the "next day" relative to the window)

    Feature order is fixed: T, u, v, q, z
    """
    T, u, v, q, z = data["T"], data["u"], data["v"], data["q"], data["z"]
    feats = np.stack([T, u, v, q, z], axis=1)  # (n_days, 5)
    n_days = feats.shape[0]

    X, y, persistence = [], [], []
    for i in range(n_days - window):
        X.append(feats[i : i + window])
        y.append(T[i + window])          # next-day actual temperature
        persistence.append(T[i + window - 1])  # "tomorrow = today" baseline
    return np.array(X), np.array(y), np.array(persistence)


def chronological_split(X, y, persist, train_frac=0.7, val_frac=0.15):
    """Split in time order (no shuffling) -- train/val/test must not leak future into past."""
    n = len(X)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    splits = {
        "train": (X[:n_train], y[:n_train], persist[:n_train]),
        "val": (X[n_train : n_train + n_val], y[n_train : n_train + n_val], persist[n_train : n_train + n_val]),
        "test": (X[n_train + n_val :], y[n_train + n_val :], persist[n_train + n_val :]),
    }
    return splits


def normalize(splits):
    """Z-score normalize features and target using TRAIN statistics only."""
    X_train = splits["train"][0]
    y_train = splits["train"][1]

    feat_mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    feat_std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-8
    y_mean = y_train.mean()
    y_std = y_train.std() + 1e-8

    norm_splits = {}
    for name, (X, y, persist) in splits.items():
        Xn = (X - feat_mean) / feat_std
        yn = (y - y_mean) / y_std
        norm_splits[name] = (Xn, yn, persist)  # persist stays in original units (it IS T)

    stats = {"feat_mean": feat_mean, "feat_std": feat_std, "y_mean": y_mean, "y_std": y_std}
    return norm_splits, stats