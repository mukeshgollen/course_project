"""Seq2seq LSTM trajectory predictor and trainer."""
import argparse
import numpy as np
import torch
import torch.nn as nn
from pursuit_evasion.config import Config
from pursuit_evasion.predictors.base import Predictor, to_ego, from_ego

SCALE, VS = 10.0, 100.0


class Seq2Seq(nn.Module):
    """LSTM encoder over ego-frame history, LSTMCell decoder over displacements."""

    def __init__(self, T, h=64):
        super().__init__()
        self.T, self.enc, self.dec, self.out = T, nn.LSTM(4, h, batch_first=True), nn.LSTMCell(2, h), nn.Linear(h, 2)

    def forward(self, x):
        """Map (B,H,2) scaled history to (B,T,2) scaled future."""
        v = torch.diff(x, dim=1, prepend=x[:, :1]) * VS
        _, (h, c) = self.enc(torch.cat([x, v], -1))
        h, c, p, d, ys = h[0], c[0], x[:, -1], v[:, -1], []
        for _ in range(self.T):
            h, c = self.dec(d, (h, c))
            d = self.out(h)
            p = p + d / VS
            ys.append(p)
        return torch.stack(ys, 1)


class LSTMPredictor(Predictor):
    """Deterministic LSTM forecast repeated K times."""

    def __init__(self, cfg, path="data/lstm.pt"):
        super().__init__(cfg)
        torch.set_num_threads(1)
        self.m = Seq2Seq(cfg.T)
        self.m.load_state_dict(torch.load(path))
        self.m.eval()

    def predict(self, hist, u_state, map=None):
        """Return (K,T,2) copies of the LSTM forecast."""
        x = torch.tensor(to_ego(hist, u_state)[None] / SCALE, dtype=torch.float32)
        with torch.no_grad():
            y = self.m(x)[0].numpy() * SCALE
        return np.repeat(from_ego(y, u_state)[None], self.cfg.K, 0)


def train(data_dir="data", out="data/lstm.pt", epochs=15, cfg=None):
    """Train Seq2Seq on dataset windows and save the best checkpoint."""
    cfg = cfg or Config()
    torch.manual_seed(0)
    load = lambda s: [torch.tensor(np.load(f"{data_dir}/{s}.npz")[k] / SCALE, dtype=torch.float32) for k in ("hist", "fut")]
    (xh, yf), (vh, vf) = load("train"), load("val")
    m = Seq2Seq(cfg.T)
    opt, best = torch.optim.Adam(m.parameters(), 2e-3), np.inf
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(xh))
        for i in range(0, len(xh), 256):
            b = perm[i:i + 256]
            loss = (m(xh[b]) - yf[b]).norm(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            err = (m(vh) - vf).norm(dim=-1) * SCALE
        print(f"epoch {ep:2d}  val ADE {err.mean():.3f} m  FDE {err[:, -1].mean():.3f} m")
        if err.mean() < best:
            best = err.mean()
            torch.save(m.state_dict(), out)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/lstm.pt")
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    train(a.data, a.out, a.epochs)
