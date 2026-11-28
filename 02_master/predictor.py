"""MASTER – Market-guided stock Transformer for cross-sectional prediction.

Paper   : MASTER: Market-Guided Stock Transformer for Stock Price Forecasting
Venue   : AAAI 2024 (arXiv:2312.15235)
Official: https://github.com/SJTU-DMTai/MASTER  (MIT; the old
          ``SJTU-Quant/MASTER`` URL redirects here)
Data     : CSI300 / CSI800, 158 Alpha158 factors + 63 market-information
          columns + label, look-back T = 8; see the repo's README for the
          Qlib-based dump and the ``model/*.pkl`` checkpoints.

Why it is interesting
---------------------
Most factor models treat each stock independently or average a
cross-section.  MASTER does both explicitly:

1. **Market-guided feature gating** – the market state at ``t`` (index returns,
   their rolling means/stds, traded amounts) becomes a vector ``m``; a softmax
   gate ``d · softmax(W m / β)`` re-weights the 158 stock features, so the model
   uses different factors in different regimes.
2. **Temporal (intra-stock) attention** – each stock attends over its own
   look-back window.
3. **Cross-sectional (inter-stock) attention** – stocks on the same date attend
   to each other, which encodes momentary correlation.
4. **Temporal aggregation** – the last hidden state queries the window, then a
   linear head produces one score per stock; the loss is MSE on
   cross-sectionally z-scored labels with the extreme 5% dropped.

This file provides
------------------
* :class:`MASTERPredictor` – the lab adapter.  ``use_torch_model=True`` builds
  the encoder from :mod:`master_torch` (a faithful re-implementation, requires
  PyTorch) and trains it per fold; otherwise a market-gated ridge proxy runs so
  the benchmark works with no deep-learning stack.
* The proxy is deliberately *not* called MASTER in the results table – the
  ``backend`` column says ``gated-ridge``.

Real run
--------
    pip install -e '.[master]'          # torch
    from core.registry import load_predictor
    model = load_predictor("02_master", use_torch_model=True, lookback=8, epochs=3)
    # X/y from core.data_loader.make_features, then fold by fold via core.backtest
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import core.base as base
from core.base import DATE_LEVEL, TICKER_LEVEL, BaseStockPredictor, RidgeFallback

#: stock-level factors (Alpha158-style stand-ins built by core.data_loader)
MASTER_FEATURES = [
    "ret_1",
    "ret_5",
    "ret_20",
    "vol_20",
    "ma_gap_20",
    "close_pos_20",
    "range_pct",
    "volume_z_20",
    "cs_mom_rank_5",
    "cs_vol_rank_20",
]

#: market-information block – the input of MASTER's feature gate
GATE_FEATURES = ["mkt_ret_1", "mkt_ret_5", "mkt_vol_20", "breadth_5"]


class MASTERPredictor(BaseStockPredictor):
    """Market-guided cross-sectional transformer (or its ridge proxy)."""

    name = "MASTER (AAAI 2024)"
    backend = "gated-ridge"
    notes = (
        "Market-guided feature gate + intra-stock & inter-stock attention over T=8 bars; "
        "torch encoder available via use_torch_model=True, otherwise a gated ridge proxy."
    )

    def __init__(
        self,
        horizon: int = 1,
        lookback: int = 8,
        d_model: int = 64,
        t_nhead: int = 4,
        s_nhead: int = 2,
        dropout: float = 0.3,
        beta: float = 5.0,
        epochs: int = 3,
        lr: float = 1e-4,
        gate_strength: float = 0.5,
        alpha: float = 1.0,
        use_pretrained: bool = False,
        use_torch_model: Optional[bool] = None,
        device: str = "cpu",
        random_state: int = 0,
    ) -> None:
        super().__init__(horizon=horizon, random_state=random_state)
        self.lookback = int(max(2, lookback))
        self.d_model = int(d_model)
        self.t_nhead = int(t_nhead)
        self.s_nhead = int(s_nhead)
        self.dropout = float(dropout)
        self.beta = float(beta)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.gate_strength = float(gate_strength)
        self.alpha = float(alpha)
        self.use_torch_model = bool(use_torch_model if use_torch_model is not None else use_pretrained)
        self.device = device
        self._ridge: Optional[RidgeFallback] = None
        self._fill: Optional[pd.Series] = None
        self._gate_fill: Optional[pd.Series] = None
        self._torch = None

    # ------------------------------------------------------------- capability
    @classmethod
    def is_available(cls) -> bool:
        try:
            import torch  # noqa: F401
        except Exception:
            return False
        return True

    # ---------------------------------------------------------------- design
    def _gate_series(self, features: pd.DataFrame) -> pd.Series:
        """Per-date market gate in ``(-1, 1)`` from the market-information block."""

        columns = [c for c in GATE_FEATURES if c in features.columns]
        if not columns:
            return pd.Series(0.0, index=features.index, name="gate")
        block = features[columns]
        if self._gate_fill is not None:
            block = block.fillna(self._gate_fill)
        z = block.sub(block.groupby(level=DATE_LEVEL).transform("mean")).div(
            block.groupby(level=DATE_LEVEL).transform("std").replace(0.0, np.nan)
        )
        return np.tanh(z.mean(axis=1)).fillna(0.0).rename("gate")

    def _design(self, features: pd.DataFrame) -> pd.DataFrame:
        columns = [c for c in MASTER_FEATURES if c in features.columns]
        if not columns:
            columns = self._numeric_columns(features)[:10]
        if not columns:
            raise ValueError("no numeric feature columns available for MASTER")
        X = features[columns].replace([np.inf, -np.inf], np.nan)
        if self._fill is not None:
            X = X.fillna(self._fill)
        gate = self._gate_series(features)
        return X.mul(1.0 + self.gate_strength * gate, axis=0)

    # ------------------------------------------------------------------- fit
    def fit(self, features: pd.DataFrame, target: pd.Series) -> "MASTERPredictor":
        base.validate_panel(features)
        y = pd.to_numeric(target.reindex(features.index), errors="coerce")
        gate_cols = [c for c in GATE_FEATURES if c in features.columns]
        self._gate_fill = features[gate_cols].median().fillna(0.0) if gate_cols else None

        if self.use_torch_model:
            if not self.is_available():
                raise ImportError(
                    "MASTERPredictor(use_torch_model=True) needs PyTorch: "
                    "`pip install -e '.[master]'`"
                )
            self._fit_torch(features, y)
            self.backend = "torch-master"
        else:
            X = self._design(features)
            self._fill = X.median(numeric_only=True).fillna(0.0)
            self._ridge = RidgeFallback(alpha=self.alpha).fit(X.fillna(self._fill), y)
            self.backend = "gated-ridge"
        self._train_index = features.index
        self._fitted = True
        return self

    def _fit_torch(self, features: pd.DataFrame, y: pd.Series) -> None:
        from master_torch import (  # type: ignore  # loaded from this directory
            MASTER,
            build_windows,
            train_master,
        )

        batches, columns = build_windows(
            features, y, lookback=self.lookback, gate_columns=GATE_FEATURES
        )
        if not batches:
            raise ValueError(
                f"MASTER needs at least {self.lookback} dates of history to build windows"
            )
        gate_start = len([c for c in columns if c not in GATE_FEATURES])
        gate_end = gate_start + len([c for c in columns if c in GATE_FEATURES])
        model = MASTER(
            d_feat=gate_start,
            d_model=self.d_model,
            t_nhead=self.t_nhead,
            s_nhead=self.s_nhead,
            T_dropout_rate=self.dropout,
            S_dropout_rate=self.dropout,
            gate_input_start_index=gate_start,
            gate_input_end_index=gate_end,
            beta=self.beta,
        )
        self._losses = train_master(
            model, batches, epochs=self.epochs, lr=self.lr, device=self.device
        )
        self._torch = model
        self._columns = columns

    # --------------------------------------------------------------- predict
    def predict(self, features: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        if self.backend == "torch-master":
            return self._predict_torch(features)
        scores = self._ridge.predict(self._design(features))
        return scores.rename("score")

    def _predict_torch(self, features: pd.DataFrame) -> pd.Series:
        from master_torch import build_windows, score_batches  # type: ignore

        # labels are unknown at prediction time; build_windows only uses them
        # to mask rows when a target is supplied
        batches, _ = build_windows(
            features, None, lookback=self.lookback, gate_columns=GATE_FEATURES
        )
        if not batches:
            raise ValueError(
                f"not enough history to build a {self.lookback}-day window for prediction"
            )
        scored = score_batches(self._torch, batches, device=self.device)
        records = {}
        for date, tickers, values in scored:
            for ticker, value in zip(tickers, np.ravel(values)):
                records[(date, ticker)] = float(value)
        series = pd.Series(records, name="score")
        series.index = pd.MultiIndex.from_tuples(series.index, names=[DATE_LEVEL, TICKER_LEVEL])
        return series.reindex(features.index)


PREDICTOR = MASTERPredictor
