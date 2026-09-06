import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from module2_vit_temporal import WeatherTransformer


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = os.path.join(
    "data",
    "module2",
    "fused_temporal_windows.npz"
)

OUTPUT_DIR = os.path.join(
    "data",
    "module2"
)

BEST_MODEL = os.path.join(
    OUTPUT_DIR,
    "weather_transformer_fused_best.pt"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 100
BATCH_SIZE = 4
LEARNING_RATE = 1e-4


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("MODULE 2 - FUSED TRANSFORMER TRAINING")
print("=" * 65)

data = np.load(INPUT_FILE)

X = data["X"].astype(np.float32)
Y = data["Y"].astype(np.float32)

print()
print("X:", X.shape)
print("Y:", Y.shape)
print("Device:", DEVICE)


# ============================================================
# CHECK DATA
# ============================================================

if X.ndim != 5:
    raise RuntimeError(
        f"Expected X shape (N,T,C,H,W), got {X.shape}"
    )

if Y.ndim != 4:
    raise RuntimeError(
        f"Expected Y shape (N,C,H,W), got {Y.shape}"
    )

N, T, C, H, W = X.shape

if C != 6:
    raise RuntimeError(
        f"Expected 6 channels, got {C}"
    )

if Y.shape[1] != 6:
    raise RuntimeError(
        f"Expected 6 target channels, got {Y.shape}"
    )

print()
print("Samples:", N)
print("Input timesteps:", T)
print("Channels:", C)
print("Grid:", H, "x", W)


# ============================================================
# CHRONOLOGICAL TRAIN / VALIDATION SPLIT
# ============================================================

split = int(N * 0.8)

X_train = X[:split]
Y_train = Y[:split]

X_val = X[split:]
Y_val = Y[split:]

print()
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


# ============================================================
# PYTORCH DATASETS
# ============================================================

train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(Y_train)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(Y_val)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# CREATE 6-CHANNEL MODEL
# ============================================================

model = WeatherTransformer(
    in_channels=6,
    out_channels=6,
    grid_size=41,
    patch_size=1,
    spatial_dim=256,
    temporal_dim=256,
    spatial_depth=6,
    temporal_depth=4,
    spatial_heads=8,
    temporal_heads=8
).to(DEVICE)

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)

print()
print("Model parameters:", parameter_count)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# TRAINING
# ============================================================

best_val_loss = float("inf")
best_epoch = -1

print()
print("=" * 65)
print("TRAINING")
print("=" * 65)

for epoch in range(1, EPOCHS + 1):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    total_train_loss = 0.0

    for xb, yb in train_loader:

        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad()

        prediction = model(xb)

        loss = criterion(
            prediction,
            yb
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_train_loss += (
            loss.item() * xb.size(0)
        )

    train_loss = (
        total_train_loss
        / len(train_dataset)
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    total_val_loss = 0.0

    with torch.no_grad():

        for xb, yb in val_loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            prediction = model(xb)

            loss = criterion(
                prediction,
                yb
            )

            total_val_loss += (
                loss.item() * xb.size(0)
            )

    val_loss = (
        total_val_loss
        / len(val_dataset)
    )


    # --------------------------------------------------------
    # SAVE BEST CHECKPOINT
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "epoch":
                    epoch,

                "best_val_loss":
                    best_val_loss,

                "in_channels":
                    6,

                "out_channels":
                    6,

                "grid_size":
                    41,

                "patch_size":
                    1
            },
            BEST_MODEL
        )


    # --------------------------------------------------------
    # PRINT PROGRESS
    # --------------------------------------------------------

    if (
        epoch == 1
        or epoch % 10 == 0
        or epoch == EPOCHS
    ):

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("=" * 65)
print("TRAINING COMPLETE")
print("=" * 65)

print(
    "Best validation loss:",
    best_val_loss
)

print(
    "Best epoch:",
    best_epoch
)

print(
    "Best model:",
    BEST_MODEL
)

if os.path.exists(BEST_MODEL):

    size_mb = (
        os.path.getsize(BEST_MODEL)
        / (1024 * 1024)
    )

    print(
        f"Checkpoint size: {size_mb:.2f} MB"
    )

print()
print("STATUS: SUCCESS")
print("=" * 65)