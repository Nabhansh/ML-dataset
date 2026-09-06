# Module 1: LSTM Next-Day Temperature Prediction

Builds an LSTM that takes 7 days of weather data (T, u, v, q, z) and
predicts next-day temperature, trained with MSE loss and compared against
a persistence baseline ("tomorrow = today").

## Why a from-scratch NumPy LSTM?

This sandbox has no internet access, so PyTorch/TensorFlow can't be
installed. Instead the LSTM is implemented **from scratch in NumPy**
(`lstm_numpy.py`) — full forward pass and manual backprop-through-time
(BPTT), no autograd. This is arguably _better_ for the first checkpoint:
every gate computation is visible and inspectable rather than hidden
inside a framework. If you later get framework access, `data.py`'s output
format is a standard `(batch, 7, 5) -> (batch,)` regression setup, so
porting to `torch.nn.LSTM` is a drop-in swap.

## Data

Real ERA5/NOAA data isn't reachable from this sandbox, so `data.py`
generates a **synthetic but physically-structured** 10-year daily series:

- **T** (temperature): seasonal cycle + AR(1) persistence + slight warming trend
- **z** (geopotential height): seasonal cycle + noise, weakly coupled to T anomalies
- **q** (specific humidity): tied to T (warmer air holds more moisture)
- **u, v** (wind components): seasonal mean + autocorrelated turbulence

Swap `generate_weather()` for a real data loader later without touching
`model.py`/`train.py` — the interface (a dict of 5 equal-length arrays) stays
the same.

## Files

| File                    | Purpose                                                                                                   |
| ----------------------- | --------------------------------------------------------------------------------------------------------- |
| `data.py`               | Synthetic weather generator + sliding-window builder + chronological train/val/test split + normalization |
| `lstm_numpy.py`         | The LSTM itself: forward pass, BPTT, Adam optimizer                                                       |
| `train.py`              | Trains the model, evaluates vs. persistence baseline, saves plots                                         |
| `explain_lstm_steps.py` | Prints gate-by-gate values for one real 7-day window — run this first                                     |
| `mse_vs_mae.py`         | Concrete MSE vs. MAE comparison (toy example + re-trained model)                                          |

## How to run

```bash
python3 explain_lstm_steps.py   # see the LSTM process one sequence, gate by gate
python3 train.py                # train + evaluate + save loss_curve.png, predictions.png
python3 mse_vs_mae.py           # MSE vs MAE, concretely
```

## Results (synthetic data, 10-year run will vary slightly by random seed)

| Model                | Test RMSE | Test MAE |
| -------------------- | --------- | -------- |
| LSTM (MSE-trained)   | ~1.66 C   | ~1.30 C  |
| Persistence baseline | ~1.68 C   | ~1.32 C  |

The LSTM edges out persistence by a small margin. **This is expected, not
a bug**: daily temperature is highly autocorrelated, so "tomorrow = today"
is already a strong baseline in most climates. A model earns its keep by
using the _other_ variables (u, v, q, z) and the full 7-day trend to shave
error off that baseline — a large blowout win over persistence would
actually be a red flag (data leakage, or synthetic data that's too easy).

## Checkpoint mapping

- **Understands how LSTM processes sequences step by step** →
  `explain_lstm_steps.py` prints the forget/input/candidate/output gates
  and the running cell + hidden state for every one of the 7 days in a
  real window, using untrained weights so the mechanics are the whole
  story (no learned patterns yet to distract from the mechanism itself).

- **Can train a regression model (not just classification)** →
  `lstm_numpy.py`'s output head is a single linear unit (`Wy`, `by`) with
  no activation, trained against a continuous target (`T` in degrees) via
  MSE — there's no softmax, no class labels, no argmax anywhere in the
  pipeline.

- **Model predicts next-day temp with reasonable RMSE** →
  `train.py` reports test RMSE/MAE in real-world degrees (inverting the
  z-score normalization first) and prints the direct percentage
  improvement over the persistence baseline, so "reasonable" has a
  concrete, checkable number rather than a vibe.

- **Understands difference between MSE and MAE loss** →
  `mse_vs_mae.py` first shows a 5-number toy example where one outlier
  makes MSE spike (it squares errors) while MAE barely moves (it's
  linear), then re-trains the _same_ LSTM architecture with an MAE
  gradient so you can compare final test RMSE/MAE side by side against
  the MSE-trained model from `train.py`.

## Extending this

- Swap in real data: replace `generate_weather()`'s return value with
  actual ERA5/NOAA station data of the same shape.
- Try a longer or shorter window than 7 days by changing `window=` in
  `build_windows()`.
- Try more hidden units, more epochs, or a second stacked LSTM layer
  (this would mean feeding `h_t` from layer 1 as the `x_t` of layer 2 at
  each timestep) to see whether the RMSE/persistence gap widens.
