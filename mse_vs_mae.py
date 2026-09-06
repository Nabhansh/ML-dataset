"""
mse_vs_mae.py
-------------
Checkpoint: "Understands difference between MSE and MAE loss."

MSE squares the error, so one large mistake contributes far more to the
loss than several small ones -- MSE punishes outliers hard and pulls
predictions toward the *mean*. MAE weighs every error linearly, so it's
more robust to outliers and pulls predictions toward the *median*.

This script makes it concrete with a tiny synthetic example, then re-trains
the LSTM with an MAE loss so you can compare the resulting test metrics
directly against train.py's MSE-trained model.
"""

import numpy as np
from data import generate_weather, build_windows, chronological_split, normalize
from lstm_numpy import LSTMRegressor
from train import iterate_minibatches, rmse, mae, evaluate


def toy_example():
    print("=== Toy example: 5 errors, one of them a big outlier ===")
    errors = np.array([0.5, -0.3, 0.4, -0.6, 5.0])  # last one is an outlier
    mse_loss = np.mean(errors ** 2)
    mae_loss = np.mean(np.abs(errors))
    print(f"errors: {errors}")
    print(f"MSE = mean(errors^2)  = {mse_loss:.3f}   <- dominated by the 5.0 outlier (5^2=25)")
    print(f"MAE = mean(|errors|)  = {mae_loss:.3f}   <- outlier only counts once, linearly")
    print("Takeaway: minimizing MSE will bend the model hard to fix that one outlier;")
    print("          minimizing MAE treats it as 'just another mistake'.\n")


def train_with_mae(model, splits, epochs=60, batch_size=32, lr=0.01, seed=0, patience=15):
    """
    Same training loop as train.py, but the gradient fed backward corresponds
    to MAE (L1) loss instead of MSE:  d(mean|y_hat-y|)/dy_hat = sign(y_hat-y)/n
    We reuse model.backward()'s BPTT machinery by overriding the dy signal.
    """
    rng = np.random.default_rng(seed)
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    best_val, best_params, since_best = np.inf, None, 0

    for epoch in range(1, epochs + 1):
        for xb, yb in iterate_minibatches(X_train, y_train, batch_size, rng):
            y_hat, cache = model.forward(xb)
            # MAE loss -- inject a custom dy into backward() by monkey-patching y_true logic:
            # backward() expects MSE's dy = 2*(y_hat-y)/n; for MAE we want dy = sign(y_hat-y)/n.
            # Simplest fix: temporarily scale so backward()'s formula reduces to the MAE gradient.
            resid = (y_hat.ravel() - yb)
            sign = np.sign(resid)
            # backward() will compute dy = 2*(y_hat - y_true)/batch internally; craft y_true
            # such that (y_hat - y_true) == sign(resid)/2, giving dy == sign(resid)/batch.
            y_true_fake = y_hat.ravel() - sign / 2.0
            grads = model.backward(cache, y_true_fake)
            model.step(grads, lr=lr)

        val_pred, _ = model.forward(X_val)
        val_loss = float(np.mean(np.abs(val_pred.ravel() - y_val)))  # true MAE for early stopping
        if val_loss < best_val:
            best_val = val_loss
            best_params = {p: getattr(model, p).copy() for p in model.params}
            since_best = 0
        else:
            since_best += 1
        if since_best >= patience:
            break

    if best_params is not None:
        for p, val in best_params.items():
            setattr(model, p, val)


def main():
    toy_example()

    print("=== Re-training the same LSTM architecture with MAE loss ===")
    data = generate_weather(n_days=3650, seed=1)
    X, y, persist = build_windows(data, window=7)
    splits = chronological_split(X, y, persist)
    norm_splits, stats = normalize(splits)

    model_mae = LSTMRegressor(n_features=5, n_hidden=16, seed=42)
    train_with_mae(model_mae, norm_splits)
    results_mae = evaluate(model_mae, norm_splits, stats, name="test")

    print(f"MAE-trained LSTM  -> test RMSE={results_mae['lstm_rmse']:.3f} C  test MAE={results_mae['lstm_mae']:.3f} C")
    print("Compare this to the MSE-trained model's numbers from train.py.")
    print("Typically: MSE training gives a slightly lower RMSE (it's optimizing that directly),")
    print("while MAE training gives a slightly lower MAE and is less thrown off by rare extreme days.")


if __name__ == "__main__":
    main()