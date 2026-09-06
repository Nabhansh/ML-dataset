"""
explain_lstm_steps.py
----------------------
Checkpoint: "Understands how LSTM processes sequences step by step."

Takes ONE real 7-day window from the dataset and a freshly-initialized LSTM,
then prints exactly what happens at each of the 7 timesteps: gate values,
how much of the cell state is kept vs overwritten, and the resulting hidden
state. Run this to build intuition before trusting the aggregate loss curves
in train.py.
"""

import numpy as np
from data import generate_weather, build_windows
from lstm_numpy import LSTMRegressor, sigmoid

np.set_printoptions(precision=3, suppress=True)


def main():
    data = generate_weather(n_days=60, seed=7)
    X, y, persist = build_windows(data, window=7)

    sample_idx = 10
    x_seq = X[sample_idx]          # (7, 5): one 7-day window, raw units
    target = y[sample_idx]
    print(f"Chosen window: 7 days of [T, u, v, q, z], predicting day-8 T = {target:.2f} C")
    print("Raw feature values per day:")
    for day, row in enumerate(x_seq):
        print(f"  day {day+1}: T={row[0]:6.2f}  u={row[1]:6.2f}  v={row[2]:6.2f}  q={row[3]:6.2f}  z={row[4]:8.2f}")

    # Normalize just this window using its own stats for a readable demo
    mean = x_seq.mean(axis=0)
    std = x_seq.std(axis=0) + 1e-8
    x_norm = (x_seq - mean) / std

    model = LSTMRegressor(n_features=5, n_hidden=4, seed=0)  # small hidden size, easy to read
    h = np.zeros((1, model.n_hidden))
    c = np.zeros((1, model.n_hidden))

    print("\nStepping through the sequence (hidden size = 4, untrained weights):\n")
    for t in range(7):
        xt = x_norm[t:t+1, :]
        z = np.concatenate([h, xt], axis=1)

        f = sigmoid(z @ model.Wf + model.bf)
        i = sigmoid(z @ model.Wi + model.bi)
        o = sigmoid(z @ model.Wo + model.bo)
        g = np.tanh(z @ model.Wc + model.bc)

        c_new = f * c + i * g
        h_new = o * np.tanh(c_new)

        print(f"--- day {t+1} ---")
        print(f"  input x_t (normalized):      {xt.ravel()}")
        print(f"  forget gate f_t (0=erase,1=keep): {f.ravel()}")
        print(f"  input gate  i_t (0=ignore,1=write): {i.ravel()}")
        print(f"  candidate   g_t (proposed new content): {g.ravel()}")
        print(f"  cell state  c_t = f*c_prev + i*g:  {c_new.ravel()}")
        print(f"  output gate o_t (0=hide,1=expose): {o.ravel()}")
        print(f"  hidden state h_t = o*tanh(c_t):    {h_new.ravel()}")
        print()

        h, c = h_new, c_new

    y_hat = h @ model.Wy + model.by
    print(f"After day 7, the final hidden state h_7 goes through a linear layer:")
    print(f"  predicted next-day T (untrained, meaningless yet) = {y_hat.item():.3f} (normalized target space)")
    print("\nThis is exactly what happens inside every training step in train.py --")
    print("just repeated over thousands of windows, with backward() adjusting the")
    print("Wf/Wi/Wo/Wc/Wy weights so the final prediction gets closer to the real next-day T.")


if __name__ == "__main__":
    main()