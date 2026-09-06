import numpy as np
import torch

from module2_vit_temporal import WeatherTransformer


# ============================================================
# PATHS
# ============================================================

DATA_PATH = r"data\module1\processed\module1_temporal_windows.npz"
MODEL_PATH = r"data\module2\weather_transformer_best.pt"


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("MODULE 2 - WEATHER PREDICTION")
print("=" * 60)
print("Device:", device)


# ============================================================
# LOAD MODULE 1 DATA
# ============================================================

data = np.load(DATA_PATH)

X = data["X"].astype(np.float32)
Y = data["Y"].astype(np.float32)

print("\nModule 1 data:")
print("X:", X.shape)
print("Y:", Y.shape)


# ============================================================
# CREATE MODEL
# ============================================================

model = WeatherTransformer(
    channels=5,
    output_channels=5,
    embed_dim=128,
    heads=8,
    spatial_blocks=6,
    temporal_blocks=4
).to(device)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("\nTrained model loaded successfully.")
print("Training epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["val_loss"])


# ============================================================
# SELECT ONE SAMPLE
# ============================================================

sample_x = torch.from_numpy(X[:1]).to(device)
sample_y = torch.from_numpy(Y[:1]).to(device)

print("\nPrediction input:")
print(tuple(sample_x.shape))


# ============================================================
# PREDICT
# ============================================================

with torch.no_grad():
    prediction = model(sample_x)


# ============================================================
# RESULTS
# ============================================================

prediction_np = prediction.cpu().numpy()
target_np = sample_y.cpu().numpy()

mae = np.mean(
    np.abs(prediction_np - target_np)
)

rmse = np.sqrt(
    np.mean(
        (prediction_np - target_np) ** 2
    )
)


print("\nPrediction output:")
print(tuple(prediction.shape))

print("\nPrediction metrics:")
print(f"MAE : {mae:.6f}")
print(f"RMSE: {rmse:.6f}")


# ============================================================
# CHANNEL STATISTICS
# ============================================================

channel_names = ["Temperature", "U Wind", "V Wind", "Humidity", "Geopotential"]

print("\nPredicted channel statistics:")

for i, name in enumerate(channel_names):

    pred_mean = prediction_np[0, i].mean()
    actual_mean = target_np[0, i].mean()

    print(
        f"{name:15s} | "
        f"Predicted mean: {pred_mean:.6f} | "
        f"Actual mean: {actual_mean:.6f}"
    )


# ============================================================
# SAVE PREDICTION
# ============================================================

output_path = r"data\module2\prediction_output.npz"

np.savez(
    output_path,
    prediction=prediction_np,
    target=target_np
)

print("\nPrediction saved to:")
print(output_path)

print("\n" + "=" * 60)
print("MODULE 2 PREDICTION: SUCCESS")
print("=" * 60)