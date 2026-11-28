"""Time-series foundation model baselines: TimesFM, Chronos, PatchTST.

These are *general-purpose* forecasters, not finance-specific models.  They are
in the lab because a financial AI claim is only meaningful next to a strong
generic baseline: if a bespoke stock model cannot beat a zero-shot time-series
foundation model on IC / Rank IC after costs, the bespoke modelling is not
earning its complexity.

| family  | paper / venue | weights | official repo |
|---------|---------------|---------|---------------|
| TimesFM | A decoder-only foundation model for time-series forecasting, ICML 2024 (arXiv:2310.10688); current release TimesFM 2.5, 3.0 | `google/timesfm-2.5-200m-pytorch` | https://github.com/google-research/timesfm (Apache-2.0) |
| Chronos | Chronos: Learning the Language of Time Series, TMLR 2024 (arXiv:2403.07815); Chronos-2 (arXiv:2510.15821) | `amazon/chronos-2`, `amazon/chronos-bolt-small` | https://github.com/amazon-science/chronos-forecasting (Apache-2.0) |
| PatchTST | A Time Series is Worth 64 Words, ICLR 2023 (arXiv:2211.14730) | trained from scratch (supervised / self-supervised) | https://github.com/yuqinie98/PatchTST (Apache-2.0) |

Key ideas
---------
* **TimesFM** – decoder-only Transformer with input/output patches; zero-shot
  point + quantile forecasts, no fine-tuning needed.
* **Chronos** – tokenizes scaled values into a fixed vocabulary and samples from
  a language-model head (original); Chronos-Bolt patches the context and emits
  quantiles directly; Chronos-2 adds multivariate and covariate support.
* **PatchTST** – patch the series into sub-series tokens and keep channels
  independent (shared embedding + shared Transformer weights); 21% MSE
  reduction over prior Transformer baselines on long-horizon benchmarks, per
  the paper.

Adapter behaviour
-----------------
The lab scores a *cross-section of expected next-period returns*: for each date
and ticker the model forecasts the close path, and the score is
``E[close(t+h)] / close(t) - 1``.  With ``use_pretrained=False`` (default) the
module uses an AR(1)-with-drift proxy on ``ret_1`` so the benchmark runs
offline; ``backend`` then reads ``ar1-fallback`` and the number is a *baseline
baseline*, not a foundation model result.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import core.base as base
from core.base import DATE_LEVEL, TICKER_LEVEL, BaseStockPredictor, RidgeFallback

BACKENDS = ("ar1", "timesfm", "chronos", "patchtst")

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


class TSFMBaselinePredictor(BaseStockPredictor):
    """Zero-shot (or trained) time-series foundation model adapter."""

    name = "TSFM baselines (TimesFM / Chronos / PatchTST)"
    backend = "ar1-fallback"
    notes = (
        "General-purpose time-series foundation models used as strong baselines: "
        "next-close forecast -> expected return; AR(1) proxy when weights are absent."
    )

    def __init__(
        self,
        horizon: int = 1,
        model: str = "ar1",
        model_id: Optional[str] = None,
        lookback: int = 512,
        device: str = "cpu",
        max_inference_dates: int = 60,
        use_pretrained: bool = False,
        kline: Optional[pd.DataFrame] = None,
        alpha: float = 1e-6,
        random_state: int = 0,
    ) -> None:
        super().__init__(horizon=horizon, random_state=random_state)
        if model not in BACKENDS:
            raise ValueError(f"model must be one of {BACKENDS}, got {model!r}")
        self.model = model
        self.model_id = model_id
        self.lookback = int(lookback)
        self.device = device
        self.max_inference_dates = int(max_inference_dates)
        self.use_pretrained = bool(use_pretrained)
        self.kline = kline
        self.alpha = float(alpha)
        self._ridge: Optional[RidgeFallback] = None
        self._fill: Optional[pd.Series] = None
        self._pipeline = None

    # ------------------------------------------------------------- capability
    @classmethod
    def is_available(cls) -> bool:
        for module in ("torch",):
            try:
                __import__(module)
            except Exception:
                return False
        return True

    def attach_kline(self, panel: pd.DataFrame) -> "TSFMBaselinePredictor":
        base.validate_panel(panel)
        if "close" not in panel.columns:
            raise ValueError("kline panel needs a 'close' column")
        self.kline = panel
        return self

    # ------------------------------------------------------------------- fit
    def fit(self, features: pd.DataFrame, target: pd.Series) -> "TSFMBaselinePredictor":
        base.validate_panel(features)
        y = pd.to_numeric(target.reindex(features.index), errors="coerce")
        want_pretrained = self.use_pretrained and self.model != "ar1"

        if want_pretrained and self.is_available() and self.kline is not None:
            self._load_pipeline()
            self.backend = self.model
        else:
            if want_pretrained:
                import warnings

                warnings.warn(
                    "TSFMBaselinePredictor: pretrained backend unavailable "
                    "(missing torch/weights or no kline panel); using the AR(1) proxy",
                    RuntimeWarning,
                    stacklevel=2,
                )
            self._fit_ar1(features, y)
            self.backend = "ar1-fallback"

        self._train_index = features.index
        self._fitted = True
        return self

    def _fit_ar1(self, features: pd.DataFrame, y: pd.Series) -> None:
        if "ret_1" not in features.columns:
            raise ValueError("the AR(1) proxy needs the 'ret_1' feature")
        x = features[["ret_1"]].replace([np.inf, -np.inf], np.nan)
        nxt = x["ret_1"].groupby(level=TICKER_LEVEL).shift(-1)
        self._ridge = RidgeFallback(alpha=self.alpha).fit(x, nxt)

    # --------------------------------------------------------------- predict
    def predict(self, features: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        if self.backend == "ar1-fallback":
            scores = self._ridge.predict(
                features[["ret_1"]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            )
            return scores.rename("score")
        if self.backend == "patchtst":
            return self._predict_patchtst(features)
        return self._predict_forecast_loop(features)

    # ------------------------------------------------------------- internals
    def _history(self, ticker: str, date: pd.Timestamp) -> Optional[pd.Series]:
        if self.kline is None:
            return None
        try:
            series = self.kline.xs(ticker, level=TICKER_LEVEL)["close"].loc[:date]
        except KeyError:
            return None
        series = series.dropna().tail(self.lookback)
        return series if len(series) >= 32 else None

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        if self.model == "timesfm":
            from timesfm import ForecastConfig, TimesFM_2p5_200M_torch  # type: ignore

            model_id = self.model_id or "google/timesfm-2.5-200m-pytorch"
            tfm = TimesFM_2p5_200M_torch.from_pretrained(model_id)
            tfm.compile(
                ForecastConfig(
                    max_context=min(self.lookback, 16_384), max_horizon=self.horizon
                )
            )
            self._pipeline = ("timesfm", tfm)
        elif self.model == "chronos":
            from chronos import Chronos2Pipeline  # type: ignore

            model_id = self.model_id or "amazon/chronos-2"
            self._pipeline = ("chronos", Chronos2Pipeline.from_pretrained(model_id))
        else:  # pragma: no cover - patchtst handles its own pipeline
            raise ValueError(f"no pipeline loader for {self.model!r}")
        return self._pipeline

    def _forecast_close(self, history: pd.Series) -> float:
        kind, pipe = self._load_pipeline()
        values = history.to_numpy(dtype=np.float32)

        if kind == "timesfm":
            point, _ = pipe.forecast(horizon=self.horizon, inputs=[values])
            return float(np.ravel(point)[-1])

        # Chronos-2: a tidy long DataFrame, one id, one target column
        context = pd.DataFrame(
            {
                "id": "asset",
                "timestamp": pd.to_datetime(history.index),
                "target": values,
            }
        )
        pred = pipe.predict_df(
            context,
            prediction_length=self.horizon,
            quantile_levels=[0.5],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )
        column = "0.5" if "0.5" in pred.columns else "predictions"
        return float(pred[column].iloc[-1])

    def _predict_forecast_loop(self, features: pd.DataFrame) -> pd.Series:
        if self.kline is None:
            raise ValueError("attach_kline(panel) is required for pretrained inference")
        dates = pd.DatetimeIndex(sorted(features.index.get_level_values(DATE_LEVEL).unique()))
        step = max(1, len(dates) // max(1, self.max_inference_dates))
        dates = dates[::step]
        tickers = list(features.index.get_level_values(TICKER_LEVEL).unique())

        records: Dict[tuple, float] = {}
        for date in dates:
            for ticker in tickers:
                history = self._history(ticker, date)
                if history is None:
                    continue
                expected = self._forecast_close(history)
                records[(date, ticker)] = expected / float(history.iloc[-1]) - 1.0

        series = pd.Series(records, name="score")
        series.index = pd.MultiIndex.from_tuples(series.index, names=[DATE_LEVEL, TICKER_LEVEL])
        return series.reindex(features.index)

    def _predict_patchtst(self, features: pd.DataFrame) -> pd.Series:
        """Fit one PatchTST over all tickers, then forecast ``horizon`` steps.

        Uses NeuralForecast's maintained PatchTST (the official repo is a
        training script, not a package):
        ``pip install neuralforecast``.
        """

        if self.kline is None:
            raise ValueError("attach_kline(panel) is required for PatchTST")
        try:
            from neuralforecast import NeuralForecast  # type: ignore
            from neuralforecast.models import PatchTST  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "PatchTST needs neuralforecast and its torch backend: "
                "`pip install neuralforecast` (official code: "
                "https://github.com/yuqinie98/PatchTST)"
            ) from exc

        tickers = list(features.index.get_level_values(TICKER_LEVEL).unique())
        frames: List[pd.DataFrame] = []
        for ticker in tickers:
            history = self._history(ticker, features.index.get_level_values(DATE_LEVEL).max())
            if history is None:
                continue
            frames.append(
                pd.DataFrame(
                    {"unique_id": ticker, "ds": pd.to_datetime(history.index), "y": history.to_numpy()}
                )
            )
        if not frames:
            raise ValueError("no ticker has enough history for PatchTST")

        long_df = pd.concat(frames, ignore_index=True)
        nf = NeuralForecast(
            models=[
                PatchTST(
                    h=self.horizon,
                    input_size=min(self.lookback, 336),
                    max_steps=200,
                    early_stop_patience_steps=5,
                )
            ],
            freq="B",
        )
        nf.fit(long_df)
        forecast = nf.predict()

        latest_close = long_df.groupby("unique_id")["y"].last()
        expected = forecast.groupby("unique_id").head(self.horizon).groupby("unique_id").tail(1)
        expected = expected.set_index("unique_id")["PatchTST"]

        dates = pd.DatetimeIndex(sorted(features.index.get_level_values(DATE_LEVEL).unique()))
        last_date = dates[-1]
        tickers_at_last = features.index[features.index.get_level_values(DATE_LEVEL) == last_date]
        records = {
            (last_date, ticker): float(expected.get(ticker, np.nan)) / float(latest_close[ticker]) - 1.0
            for _, ticker in tickers_at_last
            if ticker in expected.index
        }
        series = pd.Series(records, name="score")
        series.index = pd.MultiIndex.from_tuples(series.index, names=[DATE_LEVEL, TICKER_LEVEL])
        return series.reindex(features.index)


PREDICTOR = TSFMBaselinePredictor
