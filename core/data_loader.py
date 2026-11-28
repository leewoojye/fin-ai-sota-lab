"""OHLCV loading + causal feature construction.

Two data paths are supported:

* **Real data** – ``yfinance`` for global/US listings and ``pykrx`` for KRX
  (Korean) listings.  Both are optional dependencies; importing this module
  never requires them.
* **Offline data** – :func:`synthetic_panel` builds a deterministic,
  reproducible panel (market factor + beta + slow momentum + noise) so the
  whole benchmark and the unit tests run with no network access.

Every feature produced by :func:`make_features` at date ``t`` uses prices up to
and including the close of ``t`` only.  Labels are *forward* returns
``close[t+h] / close[t] - 1`` – that gap is what the walk-forward splitter's
embargo protects.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .base import DATE_LEVEL, TICKER_LEVEL, validate_panel

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]

_KRX_COLUMN_MAP = {
    "시가": "open",
    "고가": "high",
    "저가": "low",
    "종가": "close",
    "거래량": "volume",
    "거래대금": "amount",
}


# --------------------------------------------------------------------- real data
def load_yfinance(
    ticker: str,
    start: str,
    end: Optional[str] = None,
    interval: str = "1d",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Daily OHLCV for a global ticker via ``yfinance`` (``pip install yfinance``)."""

    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "yfinance is not installed. Run `pip install -e '.[data]'` or "
            "`pip install yfinance`."
        ) from exc

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
    )
    if raw is None or raw.empty:
        raise ValueError(f"yfinance returned no rows for {ticker!r}")
    if isinstance(raw.columns, pd.MultiIndex):
        # yfinance >= 0.2 returns (field, ticker) columns even for one symbol
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns={c: str(c).lower() for c in raw.columns})
    raw.index = pd.to_datetime(raw.index)
    raw.index.name = DATE_LEVEL
    missing = [c for c in OHLCV_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"yfinance data for {ticker!r} is missing columns: {missing}")
    return raw[OHLCV_COLUMNS].astype(float).sort_index()


def load_pykrx(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Daily OHLCV for a KRX ticker (``"005930"``) via ``pykrx``."""

    try:
        from pykrx import stock as krx  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "pykrx is not installed. Run `pip install -e '.[data]'` or "
            "`pip install pykrx`."
        ) from exc

    raw = krx.get_market_ohlcv_by_date(
        pd.Timestamp(start).strftime("%Y%m%d"), pd.Timestamp(end).strftime("%Y%m%d"), ticker
    )
    if raw is None or raw.empty:
        raise ValueError(f"pykrx returned no rows for {ticker!r} between {start} and {end}")
    raw = raw.rename(columns=_KRX_COLUMN_MAP)
    raw.index = pd.to_datetime(raw.index)
    raw.index.name = DATE_LEVEL
    return raw[[c for c in OHLCV_COLUMNS if c in raw.columns]].astype(float).sort_index()


def load_ohlcv(
    ticker: str,
    start: str = "2018-01-01",
    end: Optional[str] = None,
    source: str = "auto",
) -> pd.DataFrame:
    """Load daily OHLCV for one ticker, choosing the provider automatically.

    ``source="auto"`` sends 6-digit numeric tickers (``"005930"``) to
    ``pykrx`` and everything else (``"AAPL"``, ``"SPY"``, ``"BTC-USD"``) to
    ``yfinance``.
    """

    if source not in ("auto", "yfinance", "pykrx"):
        raise ValueError("source must be 'auto', 'yfinance' or 'pykrx'")
    if source == "auto":
        source = "pykrx" if (ticker.isdigit() and len(ticker) == 6) else "yfinance"

    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    if source == "pykrx":
        return load_pykrx(ticker, start, end)
    return load_yfinance(ticker, start, end)


def to_panel(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-ticker OHLCV frames into one long ``(date, ticker)`` panel."""

    if not frames:
        raise ValueError("to_panel needs at least one ticker frame")
    pieces = []
    for ticker, frame in frames.items():
        if frame.empty:
            continue
        part = frame.copy()
        part.columns = [str(c).lower() for c in part.columns]
        part.index.name = DATE_LEVEL
        part[TICKER_LEVEL] = str(ticker)
        pieces.append(part.set_index(TICKER_LEVEL, append=True))
    if not pieces:
        raise ValueError("all ticker frames were empty")
    panel = pd.concat(pieces).sort_index()
    panel.index = panel.index.set_names([DATE_LEVEL, TICKER_LEVEL])
    return panel


# ---------------------------------------------------------------- offline data
def synthetic_ohlcv(
    n_days: int = 756,
    seed: int = 7,
    start: str = "2021-01-04",
    ticker: str = "SYN0",
) -> pd.DataFrame:
    """One deterministic synthetic OHLCV series with a *learnable* momentum echo.

    The generator is a single-factor market with stock-specific beta, a weak
    5-day momentum component and fat-ish noise.  It is not a market model – it
    exists so the pipeline can be exercised end to end without network access.
    """

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days, name=DATE_LEVEL)
    market = rng.normal(0.0003, 0.009, n_days)
    beta = rng.uniform(0.6, 1.4)
    idio = rng.normal(0.0, 0.012, n_days)

    returns = np.zeros(n_days)
    for t in range(n_days):
        momentum = returns[max(0, t - 5) : t].mean() if t > 5 else 0.0
        returns[t] = beta * market[t] + idio[t] + 0.08 * momentum

    base = float(rng.uniform(20.0, 120.0))
    close = base * np.exp(np.cumsum(returns))
    prev_close = np.concatenate([[base], close[:-1]])
    gap = rng.normal(0.0, 0.003, n_days)
    open_ = prev_close * (1.0 + gap)
    spread = np.abs(rng.normal(0.004, 0.003, n_days))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = rng.lognormal(mean=13.0, sigma=0.35, size=n_days) * (1.0 + 8.0 * np.abs(returns))

    frame = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume.round(),
        },
        index=dates,
    )
    frame.index.name = DATE_LEVEL
    return frame


def synthetic_panel(
    n_days: int = 756,
    n_tickers: int = 12,
    seed: int = 7,
    start: str = "2021-01-04",
) -> pd.DataFrame:
    """Long ``(date, ticker)`` OHLCV panel built from independent synthetic series."""

    frames: Dict[str, pd.DataFrame] = {}
    for i in range(n_tickers):
        ticker = f"SYN{i:02d}"
        frames[ticker] = synthetic_ohlcv(
            n_days=n_days, seed=seed + 101 * i, start=start, ticker=ticker
        )
    return to_panel(frames)


# ------------------------------------------------------------------- features
def _stack_wide(frame: pd.DataFrame) -> pd.Series:
    """Wide (date x ticker) -> long (date, ticker), keeping NaN rows."""

    try:
        stacked = frame.stack(future_stack=True)  # pandas >= 2.1
    except TypeError:  # pragma: no cover - older pandas
        stacked = frame.stack(dropna=False)
    stacked.index = stacked.index.set_names([DATE_LEVEL, TICKER_LEVEL])
    return stacked


def _broadcast(series: pd.Series, columns: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        np.repeat(series.to_numpy(dtype=float)[:, None], len(columns), axis=1),
        index=series.index,
        columns=columns,
    )


def make_features(
    panel: pd.DataFrame,
    horizon: int = 1,
    include_market: bool = True,
    min_history: int = 21,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build a causal feature panel and forward-return labels.

    Parameters
    ----------
    panel : DataFrame
        Long OHLCV panel with ``(date, ticker)`` index.  ``close`` is required,
        ``open``/``high``/``low``/``volume`` are used when present.
    horizon : int
        Label horizon in trading days.
    include_market : bool
        Add market-level context columns (mean return, breadth, market
        volatility, cross-sectional momentum rank).  These are what MASTER's
        market gate consumes.
    min_history : int
        Rows whose look-back window is incomplete are dropped.

    Returns
    -------
    (features, target)
        Both share the identical index; ``target`` is
        ``close[t+horizon] / close[t] - 1``.
    """

    validate_panel(panel)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if "close" not in panel.columns:
        raise ValueError("panel must contain a 'close' column")

    wide = {c: panel[c].unstack(TICKER_LEVEL) for c in OHLCV_COLUMNS if c in panel.columns}
    close = wide["close"].sort_index()
    volume = wide.get("volume")
    eps = 1e-12

    ret_1 = close.pct_change()
    feats: Dict[str, pd.DataFrame] = {
        "ret_1": ret_1,
        "ret_5": close.pct_change(5),
        "ret_20": close.pct_change(20),
        "vol_20": ret_1.rolling(20).std(),
        "ma_gap_20": close / close.rolling(20).mean() - 1.0,
        "close_pos_20": (close - close.rolling(20).min())
        / (close.rolling(20).max() - close.rolling(20).min() + eps),
    }

    if {"high", "low", "open"} <= set(wide):
        high, low, open_ = wide["high"], wide["low"], wide["open"]
        feats["range_pct"] = (high - low) / close
        feats["body_pct"] = (close - open_) / close
        feats["upper_shadow"] = (high - np.maximum(open_, close)) / close
        feats["lower_shadow"] = (np.minimum(open_, close) - low) / close

    if volume is not None:
        vol_mean = volume.rolling(20).mean()
        vol_std = volume.rolling(20).std()
        feats["volume_z_20"] = (volume - vol_mean) / vol_std.replace(0.0, np.nan)
        feats["volume_ratio_5"] = volume.rolling(5).mean() / vol_mean.replace(0.0, np.nan)

    if include_market:
        market_ret = ret_1.mean(axis=1)
        feats["mkt_ret_1"] = _broadcast(market_ret, close.columns)
        feats["mkt_ret_5"] = _broadcast(close.pct_change(5).mean(axis=1), close.columns)
        feats["mkt_vol_20"] = _broadcast(market_ret.rolling(20).std(), close.columns)
        feats["breadth_5"] = _broadcast((close.pct_change(5) > 0).mean(axis=1), close.columns)
        feats["cs_mom_rank_5"] = feats["ret_5"].rank(axis=1, pct=True)
        feats["cs_vol_rank_20"] = feats["vol_20"].rank(axis=1, pct=True)

    feature_panel = pd.DataFrame({k: _stack_wide(v) for k, v in feats.items()}).sort_index()

    forward = (close.shift(-horizon) / close - 1.0).where(close.shift(-horizon).notna())
    target = _stack_wide(forward).reindex(feature_panel.index).rename("target")

    warm = feature_panel.index.get_level_values(DATE_LEVEL)
    del warm  # dates are used only through the notna mask below
    history_ok = (
        feature_panel["ret_1"].notna()
        & feature_panel["ma_gap_20"].notna()
        & feature_panel["vol_20"].notna()
    )
    ready = history_ok & target.notna() & feature_panel.notna().all(axis=1)
    if min_history <= 0:  # pragma: no cover - escape hatch for tiny fixtures
        ready = target.notna()
    features = feature_panel.loc[ready].astype(float)
    labels = target.loc[ready].astype(float)
    if features.empty:
        raise ValueError(
            "no usable rows after feature warm-up; provide more history "
            f"(need > {min_history} rows per ticker)"
        )
    return features, labels
