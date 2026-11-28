"""A compact, faithful PyTorch re-implementation of MASTER's encoder.

The architecture below mirrors the official release
(https://github.com/SJTU-DMTai/MASTER, MIT License, Li et al., AAAI 2024):

* ``Gate``               – market-guided feature gate, ``softmax(W·m / β) · d``
* ``TAttention``         – intra-stock (temporal) self-attention over T bars
* ``SAttention``         – inter-stock (cross-sectional) attention, one head per
                           slice, so stocks attend to each other on the same date
* ``TemporalAttention``  – temporal aggregation, query = last hidden state
* ``MASTER``             – gate, then T -> S -> temporal attention, then a
                           linear decoder to one score per stock

Only the encoder and a minimal training loop are reproduced here; the official
repository additionally ships the Qlib-based data pipeline for CSI300/CSI800
(158 Alpha158 factors + 63 market-information columns + label).

This module imports ``torch`` at import time on purpose: it is imported lazily
by ``02_master/predictor.py`` so the rest of the lab stays torch-free.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - exercised only with the optional extra
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "master_torch requires PyTorch. Install the optional extra: "
        "`pip install -e '.[master]'`"
    ) from exc


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N, T, D]
        return x + self.pe[: x.shape[1], :]


class SAttention(nn.Module):
    """Inter-stock attention: stocks on the same date attend to each other."""

    def __init__(self, d_model: int, nhead: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.temperature = math.sqrt(d_model / nhead)
        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.ModuleList([nn.Dropout(p=dropout) for _ in range(nhead)])
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x)
        q = self.qtrans(x).transpose(0, 1)  # [T, N, D]
        k = self.ktrans(x).transpose(0, 1)
        v = self.vtrans(x).transpose(0, 1)
        dim = int(self.d_model / self.nhead)

        heads = []
        for i in range(self.nhead):
            sl = slice(i * dim, None) if i == self.nhead - 1 else slice(i * dim, (i + 1) * dim)
            scores = torch.softmax(torch.matmul(q[:, :, sl], k[:, :, sl].transpose(1, 2)) / self.temperature, dim=-1)
            scores = self.attn_dropout[i](scores)
            heads.append(torch.matmul(scores, v[:, :, sl]).transpose(0, 1))
        att = torch.concat(heads, dim=-1)

        xt = x + att
        xt = self.norm2(xt)
        return xt + self.ffn(xt)


class TAttention(nn.Module):
    """Intra-stock attention: each stock attends over its own look-back window."""

    def __init__(self, d_model: int, nhead: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.ModuleList([nn.Dropout(p=dropout) for _ in range(nhead)]) if dropout > 0 else None
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x)
        q, k, v = self.qtrans(x), self.ktrans(x), self.vtrans(x)
        dim = int(self.d_model / self.nhead)

        heads = []
        for i in range(self.nhead):
            sl = slice(i * dim, None) if i == self.nhead - 1 else slice(i * dim, (i + 1) * dim)
            scores = torch.softmax(torch.matmul(q[:, :, sl], k[:, :, sl].transpose(1, 2)), dim=-1)
            if self.attn_dropout is not None:
                scores = self.attn_dropout[i](scores)
            heads.append(torch.matmul(scores, v[:, :, sl]))
        att = torch.concat(heads, dim=-1)

        xt = x + att
        xt = self.norm2(xt)
        return xt + self.ffn(xt)


class Gate(nn.Module):
    """Market-guided feature gate: ``d · softmax(W m / β)``."""

    def __init__(self, d_input: int, d_output: int, beta: float = 1.0) -> None:
        super().__init__()
        self.trans = nn.Linear(d_input, d_output)
        self.d_output = d_output
        self.beta = beta

    def forward(self, gate_input: torch.Tensor) -> torch.Tensor:
        output = torch.softmax(self.trans(gate_input) / self.beta, dim=-1)
        return self.d_output * output


class TemporalAttention(nn.Module):
    """Aggregate the T hidden states with the last one as the query."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.trans = nn.Linear(d_model, d_model, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.trans(z)
        query = h[:, -1, :].unsqueeze(-1)
        lam = torch.softmax(torch.matmul(h, query).squeeze(-1), dim=1).unsqueeze(1)
        return torch.matmul(lam, z).squeeze(1)


class MASTER(nn.Module):
    """Market-guided stock Transformer (AAAI 2024), encoder + linear decoder."""

    def __init__(
        self,
        d_feat: int,
        d_model: int = 256,
        t_nhead: int = 4,
        s_nhead: int = 2,
        T_dropout_rate: float = 0.5,
        S_dropout_rate: float = 0.5,
        gate_input_start_index: int = 0,
        gate_input_end_index: int = 0,
        beta: float = 5.0,
    ) -> None:
        super().__init__()
        if gate_input_end_index <= gate_input_start_index:
            raise ValueError("gate_input_end_index must be > gate_input_start_index")
        self.gate_input_start_index = gate_input_start_index
        self.gate_input_end_index = gate_input_end_index
        self.feature_gate = Gate(gate_input_end_index - gate_input_start_index, d_feat, beta=beta)
        self.layers = nn.Sequential(
            nn.Linear(d_feat, d_model),
            PositionalEncoding(d_model),
            TAttention(d_model=d_model, nhead=t_nhead, dropout=T_dropout_rate),
            SAttention(d_model=d_model, nhead=s_nhead, dropout=S_dropout_rate),
            TemporalAttention(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N, T, D]
        src = x[:, :, : self.gate_input_start_index]
        gate_input = x[:, -1, self.gate_input_start_index : self.gate_input_end_index]
        src = src * torch.unsqueeze(self.feature_gate(gate_input), dim=1)
        return self.layers(src).squeeze(-1)


# ------------------------------------------------------------------ training
def build_windows(
    features,
    target=None,
    lookback: int = 8,
    gate_columns: Sequence[str] | None = None,
) -> Tuple[List[dict], List[str]]:
    """Turn the long ``(date, ticker)`` panel into per-date ``(N, T, F)`` windows.

    ``target=None`` builds the windows without labels (prediction time); rows are
    then masked only by feature availability.

    Returns ``(batches, columns)`` where each batch is
    ``{"date", "tickers", "X", "y"}`` and the gate columns are the **last**
    columns so their index range can be passed to :class:`MASTER`.
    """

    import pandas as pd

    gate_columns = list(gate_columns or [])
    columns = [c for c in features.columns if c not in gate_columns] + [c for c in gate_columns if c in features.columns]
    dates = pd.DatetimeIndex(sorted(features.index.get_level_values("date").unique()))
    wide = {c: features[c].unstack("ticker").reindex(dates) for c in columns}
    y_wide = target.unstack("ticker").reindex(dates) if target is not None else None
    tickers = list(wide[columns[0]].columns)

    batches: List[dict] = []
    for i in range(lookback - 1, len(dates)):
        window_dates = dates[i - lookback + 1 : i + 1]
        mask = wide[columns[0]].iloc[i].notna()
        if y_wide is not None:
            mask = mask & y_wide.iloc[i].notna()
        if mask.sum() < 3:
            continue
        stacked = np.stack(
            [wide[c].iloc[i - lookback + 1 : i + 1].to_numpy(dtype=np.float32) for c in columns],
            axis=-1,
        )  # (T, N_all, F)
        X = stacked[:, mask.to_numpy(), :].transpose(1, 0, 2)  # (N, T, F)
        if not np.isfinite(X).all():
            continue
        if y_wide is not None:
            labels = y_wide.iloc[i].to_numpy(dtype=np.float32)[mask.to_numpy()]
        else:
            labels = np.zeros(int(mask.sum()), dtype=np.float32)
        batches.append(
            {
                "date": dates[i],
                "tickers": [t for t, keep in zip(tickers, mask.to_numpy()) if keep],
                "X": X,
                "y": labels,
                "window": window_dates,
            }
        )
    return batches, columns


def cs_zscore(y: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score of labels, as used by Qlib's CSZscoreNorm."""

    std = y.std()
    return (y - y.mean()) / std if std > 1e-12 else y - y.mean()


def train_master(
    model: "MASTER",
    batches: Iterable[dict],
    epochs: int = 5,
    lr: float = 1e-4,
    device: str = "cpu",
    drop_extreme: float = 0.025,
) -> List[float]:
    """MSE on cross-sectionally standardized labels, extremes dropped as in the paper."""

    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses: List[float] = []
    for _ in range(max(1, epochs)):
        epoch_loss, n = 0.0, 0
        for batch in batches:
            y = cs_zscore(batch["y"].astype(np.float64))
            keep = np.ones_like(y, dtype=bool)
            if drop_extreme > 0 and len(y) > 20:
                lo, hi = np.quantile(y, [drop_extreme, 1 - drop_extreme])
                keep = (y >= lo) & (y <= hi)
            x = torch.from_numpy(batch["X"][keep]).to(device)
            yt = torch.from_numpy(y[keep].astype(np.float32)).to(device)
            pred = model(x)
            loss = torch.mean((pred - yt) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            n += 1
        losses.append(epoch_loss / max(1, n))
    return losses


@torch.no_grad()
def score_batches(model: "MASTER", batches: Iterable[dict], device: str = "cpu") -> List[Tuple[object, List[str], np.ndarray]]:
    """Return ``(date, tickers, scores)`` per batch for the backtester."""

    model.to(device).eval()
    out: List[Tuple[object, List[str], np.ndarray]] = []
    for batch in batches:
        x = torch.from_numpy(batch["X"]).to(device)
        out.append((batch["date"], batch["tickers"], model(x).cpu().numpy()))
    return out
