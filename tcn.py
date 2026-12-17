"""TCN ringan (Bai dkk., 2018) untuk prediksi 168 jam secara langsung, hanya untuk backtest offline.

Masukan: 336 jam terakhir (univariat), dinormalisasi per jendela dengan rata-rata dan simpangan bakunya
sendiri. Tujuh blok residual, masing-masing dua konvolusi kausal ber-dilasi (kernel 3, 16 kanal,
dilasi 1, 2, ..., 64; receptive field 509 jam, jadi mencakup seluruh 336 jam masukan), dropout 0,1;
kepala linear mengeluarkan 168 jam sekaligus dari keadaan tersembunyi pada langkah waktu terakhir.
Dilatih ulang di setiap titik asal pada jendela yang diambil tiap 8 jam dari 365 hari terakhir
(Adam lr 1e-3, MSE, batch 64, maks. 15 epoch, early stopping patience 3 pada 10% jendela terakhir,
seed 0).
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

L, H = 336, 168
torch.set_num_threads(2)


class Block(nn.Module):
    def __init__(self, c, d, p=0.1):
        super().__init__()
        self.pad = 2 * d
        self.c1 = nn.Conv1d(c, c, 3, dilation=d)
        self.c2 = nn.Conv1d(c, c, 3, dilation=d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        y = torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0))))
        y = self.drop(y)
        y = torch.relu(self.c2(nn.functional.pad(y, (self.pad, 0))))
        return torch.relu(x + self.drop(y))


class TCN(nn.Module):
    def __init__(self, c=16, dil=(1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        self.inp = nn.Conv1d(1, c, 1)
        self.blocks = nn.Sequential(*[Block(c, d) for d in dil])
        self.head = nn.Linear(c, H)

    def forward(self, x):  # x: (B, L)
        h = self.blocks(self.inp(x.unsqueeze(1)))
        return self.head(h[:, :, -1])


def _norm(W):
    """Normalisasi per sampel (instance normalization): skala dari 336 jam masukan saja."""
    mu = W[:, :L].mean(1, keepdims=True); sd = W[:, :L].std(1, keepdims=True) + 1e-3
    return (W - mu) / sd, mu, sd


def forecast_tcn(history: pd.Series, horizon: int = H, epochs: int = 15, seed: int = 0, stride: int = 8):
    assert horizon <= H
    torch.manual_seed(seed); np.random.seed(seed)
    y = history.values[-(365 * 24):].astype(np.float32)
    W = np.lib.stride_tricks.sliding_window_view(y, L + H)[::stride]
    W, _, _ = _norm(W)
    X, Y = torch.tensor(W[:, :L].copy()), torch.tensor(W[:, L:].copy())
    n = len(X); nv = max(1, n // 10)
    Xt, Yt, Xv, Yv = X[:-nv], Y[:-nv], X[-nv:], Y[-nv:]
    m = TCN(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train()
        for idx in torch.randperm(len(Xt), generator=g).split(64):
            opt.zero_grad(); loss = nn.functional.mse_loss(m(Xt[idx]), Yt[idx]); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(m(Xv), Yv).item()
        if v < best - 1e-4:
            best, bad = v, 0; best_state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 3: break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        x = y[-L:][None, :]
        mu, sd = x.mean(), x.std() + 1e-3
        p = m(torch.tensor((x - mu) / sd)).numpy()[0] * sd + mu
    return np.clip(p[:horizon], 0, None)
