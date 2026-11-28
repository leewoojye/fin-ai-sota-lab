"""Kronos – a foundation model for the "language" of financial K-lines.

Paper   : Kronos: A Foundation Model for the Language of Financial Markets
Venue   : AAAI 2026 (accepted 2025-11-10); arXiv:2508.02739
Official: https://github.com/shiyu-coder/Kronos  (MIT)
Weights : https://huggingface.co/NeoQuasar/Kronos-small ,
          https://huggingface.co/NeoQuasar/Kronos-base ,
          https://huggingface.co/NeoQuasar/Kronos-mini
Architecture
------------
Two stages.  (1) A tokenizer quantizes continuous multi-dimensional K-line
bars (OHLCV) into *hierarchical discrete tokens* (a coarse "pre" token plus a
fine "post" token, Binary Spherical Quantization).  (2) A decoder-only
autoregressive Transformer is pre-trained on those token streams over data
from 45+ global exchanges, so one model can serve forecasting, imputation and
generation.  Forecasting is therefore sampling: ``T``, ``top_p`` and
``sample_count`` control the trajectory ensemble.

This file provides
------------------
* :class:`KronosPredictor` – a :class:`core.base.BaseStockPredictor` adapter.
  With ``use_pretrained=True`` and a K-line panel attached it calls the
  official ``KronosPredictor`` and converts sampled future closes into an
  expected-return score.
* A dependency-free fallback ("ridge on K-line shape features") that runs the
  same interface on any machine, so the benchmark in ``examples/`` executes
  offline.  The fallback is *not* Kronos – it is a bar-shape baseline used to
  prove the plumbing and to give a reference row in the comparison table.

Quick start with the real backbone
----------------------------------
    git clone https://github.com/shiyu-coder/Kronos /opt/Kronos
    pip install -r /opt/Kronos/requirements.txt
    export PYTHONPATH=/opt/Kronos:$PYTHONPATH      # exposes `model`
    pip install -e '.[kronos]'

    from core.registry import load_predictor
    from core.data_loader import load_ohlcv, to_panel, make_features

    panel = to_panel({"AAPL": load_ohlcv("AAPL", "2022-01-01"),
                      "MSFT": load_ohlcv("MSFT", "2022-01-01")})
    X, y = make_features(panel, horizon=1)
    model = load_predictor("01_kronos", use_pretrained=True, kline=panel)
    signal = model.fit(X.loc[:"2023-12-31"], y.loc[:"2023-12-31"]).predict_signal(X.loc["2024-01-01":])
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import core.base as base
from core.base import DATE_LEVEL, TICKER_LEVEL, BaseStockPredictor, RidgeFallback

#: bar-shape features the fallback regresses on – the closest cheap analogue of
#: what a K-line tokenizer "sees" (body/shadow geometry, range, volume pressure)
KLINE_FEATURES = [
    "body_pct",
    "upper_shadow",
    "lower_shadow",
    "range_pct",
    "volume_z_20",
    "volume_ratio_5",
    "ret_1",
    "ret_5",
    "vol_20",
    "ma_gap_20",
    "close_pos_20",
]

_PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


class KronosPredictor(BaseStockPredictor):
    """Adapter exposing Kronos' next-bar sampler through the lab interface."""

    name = "Kronos (AAAI 2026)"
    backend = "ridge-kline"
    notes = (
        "K-line foundation model: hierarchical discrete tokenizer + autoregressive "
        "Transformer over OHLCV tokens; falls back to a bar-shape ridge model "
        "when the backbone/weights are not installed."
    )

    def __init__(
        self,
        horizon: int = 1,
        model_id: str = "NeoQuasar/Kronos-small",
        tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base",
        max_context: int = 512,
        lookback: int = 400,
        device: Optional[str] = None,
        temperature: float = 1.0,
        top_p: float = 0.9,
        sample_count: int = 1,
        use_pretrained: bool = False,
        kline: Optional[pd.DataFrame] = None,
        alpha: float = 1.0,
        # sampling ``sample_count`` trajectories for every date x ticker is
        # expensive; cap the number of evaluated dates (evenly strided)
        max_inference_dates: int = 60,
        random_state: int = 0,
    ) -> None:
        super().__init__(horizon=horizon, random_state=random_state)
        self.model_id = model_id
        self.tokenizer_id = tokenizer_id
        self.max_context = int(max_context)
        self.lookback = int(max(32, min(lookback, self.max_context)))
        self.device = device
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.sample_count = int(sample_count)
        self.use_pretrained = bool(use_pretrained)
        self.kline = kline
        self.alpha = float(alpha)
        self.max_inference_dates = int(max_inference_dates)
        self._ridge: Optional[RidgeFallback] = None
        self._fill: Optional[pd.Series] = None
        self._official = None

    # ------------------------------------------------------------- capability
    @classmethod
    def is_available(cls) -> bool:
        try:
            import torch  # noqa: F401
            import huggingface_hub  # noqa: F401
        except Exception:
            return False
        return True

    def attach_kline(self, panel: pd.DataFrame) -> "KronosPredictor":
        """Attach the raw OHLCV panel the tokenizer needs as context."""

        base.validate_panel(panel)
        missing = [c for c in _PRICE_COLUMNS if c not in panel.columns]
        if missing:
            raise ValueError(f"K-line panel is missing columns: {missing}")
        self.kline = panel
        return self

    # ------------------------------------------------------------------- fit
    def fit(self, features: pd.DataFrame, target: pd.Series) -> "KronosPredictor":
        X = self._fallback_matrix(features)
        y = pd.to_numeric(target.reindex(X.index), errors="coerce")

        if self.use_pretrained and self.is_available() and self.kline is not None:
            # the backbone is zero-shot: no gradient step, only a context check
            if len(self.kline) == 0:
                raise ValueError("kline panel is empty")
            self._load_backbone()
            self.backend = "kronos-pretrained"
            self._train_index = X.index
            self._fitted = True
            return self

        if self.use_pretrained and self.kline is None:
            import warnings

            warnings.warn(
                "KronosPredictor(use_pretrained=True) needs `kline=<OHLCV panel>`; "
                "falling back to the bar-shape ridge model",
                RuntimeWarning,
                stacklevel=2,
            )

        self._fill = X.median(numeric_only=True).fillna(0.0)
        self._ridge = RidgeFallback(alpha=self.alpha).fit(X.fillna(self._fill), y)
        self.backend = "ridge-kline"
        self._train_index = X.index
        self._fitted = True
        return self

    # --------------------------------------------------------------- predict
    def predict(self, features: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        if self.backend == "kronos-pretrained":
            return self._predict_with_backbone(features)
        X = self._fallback_matrix(features)
        scores = self._ridge.predict(X.fillna(self._fill))
        return scores.rename("score")

    # -------------------------------------------------------------- internals
    def _fallback_matrix(self, features: pd.DataFrame) -> pd.DataFrame:
        base.validate_panel(features)
        columns = [c for c in KLINE_FEATURES if c in features.columns]
        if not columns:
            columns = self._numeric_columns(features)[:10]
        if not columns:
            raise ValueError("no numeric feature columns available for the fallback")
        return features[columns].replace([np.inf, -np.inf], np.nan)

    def _load_backbone(self):
        """Import the official implementation lazily (package name: ``model``)."""

        if self._official is not None:
            return self._official
        try:
            from model import (  # type: ignore  # official repo layout
                Kronos,
                KronosPredictor as OfficialKronosPredictor,
                KronosTokenizer,
            )
        except ImportError as exc:  # pragma: no cover - needs the real repo
            raise ImportError(
                "The official Kronos package was not found. Clone "
                "https://github.com/shiyu-coder/Kronos, install its requirements and "
                "put the repository root on PYTHONPATH (it exposes the `model` package)."
            ) from exc

        tokenizer = KronosTokenizer.from_pretrained(self.tokenizer_id)
        backbone = Kronos.from_pretrained(self.model_id)
        self._official = OfficialKronosPredictor(
            backbone,
            tokenizer,
            device=self.device,
            max_context=self.max_context,
        )
        return self._official

    def _predict_with_backbone(self, features: pd.DataFrame) -> pd.Series:
        """Sample future bars per ticker and turn them into expected returns."""

        if self.kline is None:
            raise ValueError("attach_kline(panel) is required for pretrained inference")
        official = self._load_backbone()

        fundamentals = features.index  # (date, ticker) rows to score
        dates = pd.DatetimeIndex(fundamentals.get_level_values(DATE_LEVEL).unique()).sort_values()
        step = max(1, len(dates) // max(1, self.max_inference_dates))
        dates = dates[::step]

        scores = {}
        for date in dates:
            for ticker in fundamentals.get_level_values(TICKER_LEVEL).unique():
                try:
                    history = self.kline.xs(ticker, level=TICKER_LEVEL).loc[:date].tail(self.lookback)
                except KeyError:
                    continue
                if len(history) < 32:
                    continue
                context = history[_PRICE_COLUMNS].copy()
                last_close = float(context["close"].iloc[-1])
                if not np.isfinite(last_close) or last_close <= 0:
                    continue
                future = pd.bdate_range(
                    pd.Timestamp(date) + pd.offsets.BDay(1), periods=self.horizon, name="timestamps"
                )
                forecast = official.predict(
                    df=context,
                    x_timestamp=pd.Series(context.index, index=context.index),
                    y_timestamp=pd.Series(future, index=future),
                    pred_len=self.horizon,
                    T=self.temperature,
                    top_p=self.top_p,
                    sample_count=self.sample_count,
                    verbose=False,
                )
                expected_close = float(np.nanmean(np.asarray(forecast["close"])))
                scores[(date, ticker)] = expected_close / last_close - 1.0

        series = pd.Series(scores, name="score")
        series.index = pd.MultiIndex.from_tuples(series.index, names=[DATE_LEVEL, TICKER_LEVEL])
        return series.reindex(fundamentals)


PREDICTOR = KronosPredictor
