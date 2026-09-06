"""
lstm_numpy.py
-------------
A single-layer LSTM implemented from scratch in NumPy, for many-to-one
regression: consume a (7, n_features) sequence, output 1 scalar (next-day T).

Written out explicitly (no autograd) on purpose -- the whole point of this
checkpoint is to *see* how an LSTM processes a sequence step by step:
    for each day in the 7-day window:
        forget gate  f_t -> how much of the old cell state to keep
        input gate   i_t -> how much of the new candidate to write in
        candidate    g_t -> the new information proposed this step
        cell state   c_t = f_t * c_{t-1} + i_t * g_t   (the "memory")
        output gate  o_t -> how much of the cell state to expose
        hidden state h_t = o_t * tanh(c_t)             (what gets passed on)
After the last (7th) day, h_7 is fed through a linear layer to predict T.
"""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMRegressor:
    def __init__(self, n_features, n_hidden, seed=42):
        rng = np.random.default_rng(seed)
        n_z = n_features + n_hidden  # size of concat([h_prev, x_t])
        scale = 1.0 / np.sqrt(n_z)

        def init(shape):
            return rng.uniform(-scale, scale, size=shape)

        self.n_features = n_features
        self.n_hidden = n_hidden

        # Gate weights: each maps concat([h_prev, x_t]) -> n_hidden
        self.Wf = init((n_z, n_hidden)); self.bf = np.ones(n_hidden)   # forget gate (bias=1: start "remember by default")
        self.Wi = init((n_z, n_hidden)); self.bi = np.zeros(n_hidden)  # input gate
        self.Wo = init((n_z, n_hidden)); self.bo = np.zeros(n_hidden)  # output gate
        self.Wc = init((n_z, n_hidden)); self.bc = np.zeros(n_hidden)  # candidate cell value
        self.Wy = init((n_hidden, 1));   self.by = np.zeros(1)         # output regression head

        self.params = ["Wf", "bf", "Wi", "bi", "Wo", "bo", "Wc", "bc", "Wy", "by"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}  # Adam moment 1
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}  # Adam moment 2
        self.t = 0

    def forward(self, X):
        """
        X: (batch, T_steps, n_features)
        Returns y_hat: (batch, 1) and a cache needed for backward().
        """
        batch, T_steps, _ = X.shape
        H = self.n_hidden
        h = np.zeros((batch, H))
        c = np.zeros((batch, H))

        cache = {"X": X, "h": [h], "c": [c], "f": [], "i": [], "o": [], "g": [], "z": []}

        for t in range(T_steps):
            xt = X[:, t, :]
            z = np.concatenate([h, xt], axis=1)  # (batch, H + n_features)

            f = sigmoid(z @ self.Wf + self.bf)
            i = sigmoid(z @ self.Wi + self.bi)
            o = sigmoid(z @ self.Wo + self.bo)
            g = np.tanh(z @ self.Wc + self.bc)

            c = f * c + i * g          # update memory
            h = o * np.tanh(c)         # decide what to expose

            cache["z"].append(z)
            cache["f"].append(f); cache["i"].append(i)
            cache["o"].append(o); cache["g"].append(g)
            cache["h"].append(h); cache["c"].append(c)

        y_hat = h @ self.Wy + self.by  # linear head on the FINAL hidden state
        cache["y_hat"] = y_hat
        return y_hat, cache

    def backward(self, cache, y_true, clip_norm=5.0):
        """Backprop-through-time. y_true: (batch,). Returns dict of gradients."""
        X = cache["X"]
        batch, T_steps, _ = X.shape
        H = self.n_hidden
        y_hat = cache["y_hat"]

        # dMSE/dy_hat  where loss = mean((y_hat - y)^2)
        dy = 2.0 * (y_hat - y_true.reshape(-1, 1)) / batch  # (batch,1)

        grads = {p: np.zeros_like(getattr(self, p)) for p in self.params}

        h_last = cache["h"][T_steps]
        grads["Wy"] = h_last.T @ dy
        grads["by"] = dy.sum(axis=0)

        dh_next = dy @ self.Wy.T          # (batch, H)
        dc_next = np.zeros((batch, H))

        for t in reversed(range(T_steps)):
            f, i, o, g = cache["f"][t], cache["i"][t], cache["o"][t], cache["g"][t]
            c_t = cache["c"][t + 1]
            c_prev = cache["c"][t]
            z = cache["z"][t]

            dh = dh_next
            do = dh * np.tanh(c_t)
            dc = dh * o * (1 - np.tanh(c_t) ** 2) + dc_next

            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc_prev = dc * f

            df_raw = df * f * (1 - f)
            di_raw = di * i * (1 - i)
            do_raw = do * o * (1 - o)
            dg_raw = dg * (1 - g ** 2)

            grads["Wf"] += z.T @ df_raw; grads["bf"] += df_raw.sum(axis=0)
            grads["Wi"] += z.T @ di_raw; grads["bi"] += di_raw.sum(axis=0)
            grads["Wo"] += z.T @ do_raw; grads["bo"] += do_raw.sum(axis=0)
            grads["Wc"] += z.T @ dg_raw; grads["bc"] += dg_raw.sum(axis=0)

            dz = (df_raw @ self.Wf.T + di_raw @ self.Wi.T
                  + do_raw @ self.Wo.T + dg_raw @ self.Wc.T)

            dh_next = dz[:, :H]
            dc_next = dc_prev

        # Global-norm gradient clipping (plain numpy LSTMs can explode without it)
        total_norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
        if total_norm > clip_norm:
            scale = clip_norm / (total_norm + 1e-8)
            for p in grads:
                grads[p] *= scale

        return grads

    def step(self, grads, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        """One Adam optimizer update."""
        self.t += 1
        for p in self.params:
            g = grads[p]
            self.m[p] = beta1 * self.m[p] + (1 - beta1) * g
            self.v[p] = beta2 * self.v[p] + (1 - beta2) * (g ** 2)
            m_hat = self.m[p] / (1 - beta1 ** self.t)
            v_hat = self.v[p] / (1 - beta2 ** self.t)
            new_val = getattr(self, p) - lr * m_hat / (np.sqrt(v_hat) + eps)
            setattr(self, p, new_val)

    def predict(self, X):
        y_hat, _ = self.forward(X)
        return y_hat.ravel()