import os
import numpy as np

INPUT_FILE = os.path.join(
    "data",
    "module1",
    "fusion",
    "era5_goes_7day_fused_dataset.npz"
)

OUTPUT_DIR = os.path.join(
    "data",
    "module2"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "fused_temporal_windows.npz"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("MODULE 2 - FUSED DATA WINDOW CREATION")
print("=" * 65)

data = np.load(INPUT_FILE)

fused = data["data"].astype(np.float32)

print()
print("Input fused data:", fused.shape)

# Data:
# (T, C, H, W)
#
# T = 28
# C = 6
# H = 41
# W = 41

T, C, H, W = fused.shape

if T < 4:
    raise RuntimeError(
        "Need at least 4 timesteps."
    )

# 3 timesteps input -> 1 timestep target
WINDOW = 3

X_list = []
Y_list = []

for i in range(T - WINDOW):

    X_list.append(
        fused[i:i + WINDOW]
    )

    Y_list.append(
        fused[i + WINDOW]
    )

X = np.stack(X_list).astype(
    np.float32
)

Y = np.stack(Y_list).astype(
    np.float32
)

print()
print("X:", X.shape)
print("Y:", Y.shape)

print()
print("X:", X.shape)
print("Y:", Y.shape)

np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    Y=Y,
    channels=data["channels"],
    latitude=data["latitude"],
    longitude=data["longitude"]
)

print()
print("Saved:")
print(OUTPUT_FILE)

print()
print("=" * 65)
print("FUSED WINDOWS: SUCCESS")
print("=" * 65)