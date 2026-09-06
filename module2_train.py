import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from module2_vit_temporal import WeatherTransformer


# ============================================================
# CONFIG
# ============================================================

DATA_PATH = r"data\module1\processed\module1_temporal_windows.npz"
MODEL_DIR = r"data\module2"
MODEL_PATH = os.path.join(MODEL_DIR, "weather_transformer_best.pt")

EPOCHS = 100
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
TRAIN_RATIO = 0.8

os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("MODULE 2 - WEATHER TRANSFORMER TRAINING")
print("=" * 60)
print("Device:", device)


# ============================================================
# 1. LOAD MODULE 1 DATA
# ============================================================

data = np.load(DATA_PATH)

X = data["X"].astype(np.float32)
Y = data["Y"].astype(np.float32)

print("\nLoaded data:")
print("X:", X.shape)
print("Y:", Y.shape)


# ============================================================
# 2. CHRONOLOGICAL TRAIN/VALIDATION SPLIT
# ============================================================

n_samples = len(X)
train_size = int(n_samples * TRAIN_RATIO)

X_train = X[:train_size]
Y_train = Y[:train_size]

X_val = X[train_size:]
Y_val = Y[train_size:]

print("\nDataset split:")
print("Training:", X_train.shape, Y_train.shape)
print("Validation:", X_val.shape, Y_val.shape)


# ============================================================
# 3. PYTORCH DATASETS
# ============================================================

X_train = torch.from_numpy(X_train)
Y_train = torch.from_numpy(Y_train)

X_val = torch.from_numpy(X_val)
Y_val = torch.from_numpy(Y_val)

train_dataset = TensorDataset(X_train, Y_train)
val_dataset = TensorDataset(X_val, Y_val)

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
# 4. CREATE MODEL
# ============================================================

model = WeatherTransformer(
    channels=5,
    output_channels=5,
    embed_dim=128,
    heads=8,
    spatial_blocks=6,
    temporal_blocks=4
).to(device)

print("\nModel created.")
print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)


# ============================================================
# 5. LOSS + OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# 6. TRAINING LOOP
# ============================================================

best_val_loss = float("inf")

print("\nStarting training...\n")

for epoch in range(1, EPOCHS + 1):

    # -------------------------
    # TRAIN
    # -------------------------

    model.train()

    train_loss = 0.0

    for batch_x, batch_y in train_loader:

        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        predictions = model(batch_x)

        loss = criterion(predictions, batch_y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        train_loss += loss.item() * batch_x.size(0)

    train_loss /= len(train_loader.dataset)


    # -------------------------
    # VALIDATION
    # -------------------------

    model.eval()

    val_loss = 0.0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for batch_x, batch_y in val_loader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            predictions = model(batch_x)

            loss = criterion(predictions, batch_y)

            val_loss += loss.item() * batch_x.size(0)

            all_predictions.append(
                predictions.cpu()
            )

            all_targets.append(
                batch_y.cpu()
            )

    val_loss /= len(val_loader.dataset)

    predictions_all = torch.cat(all_predictions)
    targets_all = torch.cat(all_targets)

    mae = torch.mean(
        torch.abs(predictions_all - targets_all)
    ).item()

    rmse = torch.sqrt(
        torch.mean(
            (predictions_all - targets_all) ** 2
        )
    ).item()


    # -------------------------
    # SAVE BEST MODEL
    # -------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "mae": mae,
                "rmse": rmse,
            },
            MODEL_PATH
        )

        saved = " ★ BEST"

    else:
        saved = ""


    # -------------------------
    # PRINT
    # -------------------------

    if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"MAE: {mae:.6f} | "
            f"RMSE: {rmse:.6f}"
            f"{saved}"
        )


# ============================================================
# 7. FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("MODULE 2 TRAINING COMPLETE")
print("=" * 60)

print("Best validation loss:", best_val_loss)
print("Best model:", MODEL_PATH)

print("\nModel metrics:")
print("MAE :", mae)
print("RMSE:", rmse)

print("\nSTATUS: SUCCESS")