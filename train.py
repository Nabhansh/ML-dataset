"""
train.py
--------
End-to-end: generate data -> build 7-day windows -> train LSTM (MSE loss)
-> compare against the persistence baseline (tomorrow = today) -> report
RMSE/MAE for both, and also train once with an MAE-style loss to make the
MSE-vs-MAE difference concrete (checkpoint #4).

Run:  python3 train.py
Outputs: loss_curve.png, predictions.png, metrics.json (in this folder)
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import generate_weather, build_windows, chronological_split, normalize
from lstm_numpy import LSTMRegressor


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred, true):
    return float(np.mean(np.abs(pred - true)))


def iterate_minibatches(X, y, batch_size, rng, shuffle=True):
    n = len(X)
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, n, batch_size):
        b = idx[start : start + batch_size]
        yield X[b], y[b]


def train_model(model, splits, epochs=60, batch_size=32, lr=0.01, seed=0,
                 verbose=True, patience=10):
    rng = np.random.default_rng(seed)
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]

    history = {"train_loss": [], "val_loss": []}
    best_val = np.inf
    best_params = None
    epochs_since_best = 0

    for epoch in range(1, epochs + 1):
        epoch_losses = []
        for xb, yb in iterate_minibatches(X_train, y_train, batch_size, rng):
            y_hat, cache = model.forward(xb)
            loss = np.mean((y_hat.ravel() - yb) ** 2)
            epoch_losses.append(loss)
            grads = model.backward(cache, yb)
            model.step(grads, lr=lr)

        train_loss = float(np.mean(epoch_losses))
        val_pred, _ = model.forward(X_val)
        val_loss = float(np.mean((val_pred.ravel() - y_val) ** 2))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_params = {p: getattr(model, p).copy() for p in model.params}
            epochs_since_best = 0
        else:
            epochs_since_best += 1

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"epoch {epoch:3d}  train_mse(norm)={train_loss:.4f}  val_mse(norm)={val_loss:.4f}")

        if epochs_since_best >= patience:
            if verbose:
                print(f"   early stopping at epoch {epoch} (best val {best_val:.4f} at epoch {epoch - epochs_since_best})")
            break

    # Restore the best-on-validation weights (avoids reporting an overfit model)
    if best_params is not None:
        for p, val in best_params.items():
            setattr(model, p, val)

    return history


def evaluate(model, splits, stats, name="test"):
    X, y, persist = splits[name]
    y_hat_norm = model.predict(X)
    y_hat = y_hat_norm * stats["y_std"] + stats["y_mean"]     # back to real degrees
    y_true = y * stats["y_std"] + stats["y_mean"]

    lstm_rmse = rmse(y_hat, y_true)
    lstm_mae = mae(y_hat, y_true)
    persist_rmse = rmse(persist, y_true)
    persist_mae = mae(persist, y_true)

    return {
        "lstm_rmse": lstm_rmse, "lstm_mae": lstm_mae,
        "persistence_rmse": persist_rmse, "persistence_mae": persist_mae,
        "y_true": y_true, "y_hat": y_hat, "persist": persist,
    }


def main():
    print("1) Generating synthetic 10-year daily weather series (T,u,v,q,z)...")
    data = generate_weather(n_days=3650, seed=1)

    print("2) Building 7-day sliding windows -> next-day T target...")
    X, y, persist = build_windows(data, window=7)
    splits = chronological_split(X, y, persist)
    norm_splits, stats = normalize(splits)
    print(f"   train={len(splits['train'][0])}  val={len(splits['val'][0])}  test={len(splits['test'][0])}")

    print("3) Training LSTM (MSE loss, from-scratch NumPy BPTT)...")
    model = LSTMRegressor(n_features=5, n_hidden=16, seed=42)
    history = train_model(model, norm_splits, epochs=100, batch_size=32, lr=0.01, patience=15)

    print("4) Evaluating on held-out test set vs. persistence baseline...")
    results = evaluate(model, norm_splits, stats, name="test")
    print(f"   LSTM        RMSE={results['lstm_rmse']:.3f} C   MAE={results['lstm_mae']:.3f} C")
    print(f"   Persistence RMSE={results['persistence_rmse']:.3f} C   MAE={results['persistence_mae']:.3f} C")

    improvement = 100 * (1 - results["lstm_rmse"] / results["persistence_rmse"])
    print(f"   -> LSTM improves RMSE over persistence by {improvement:.1f}%")

    # --- Save loss curve ---
    plt.figure(figsize=(7, 4))
    plt.plot(history["train_loss"], label="train loss (norm. MSE)")
    plt.plot(history["val_loss"], label="val loss (norm. MSE)")
    plt.xlabel("epoch"); plt.ylabel("MSE (normalized units)")
    plt.title("Training curve"); plt.legend(); plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=130)
    plt.close()

    # --- Save predictions plot (first 120 test days) ---
    n_show = min(120, len(results["y_true"]))
    plt.figure(figsize=(10, 4))
    plt.plot(results["y_true"][:n_show], label="actual T", linewidth=1.5)
    plt.plot(results["y_hat"][:n_show], label="LSTM prediction", linewidth=1.2)
    plt.plot(results["persist"][:n_show], label="persistence baseline", linewidth=1.0, linestyle="--")
    plt.xlabel("test day"); plt.ylabel("Temperature (C)")
    plt.title("Next-day temperature: LSTM vs. persistence (test set, first 120 days)")
    plt.legend(); plt.tight_layout()
    plt.savefig("predictions.png", dpi=130)
    plt.close()

    metrics = {k: v for k, v in results.items() if k not in ("y_true", "y_hat", "persist")}
    metrics["improvement_pct_rmse"] = improvement
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved: loss_curve.png, predictions.png, metrics.json")


if __name__ == "__main__":
    main()