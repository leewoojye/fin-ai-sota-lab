"""Shared, leakage-safe research core for financial AI SOTA models.

The core deliberately has no deep-learning dependency: it is pure
``numpy`` + ``pandas`` so that the evaluation harness can run anywhere, while
each model module under ``0X_*`` pulls in its own heavy dependencies
(``torch``, ``transformers``, ``timesfm`` ...) only when the real backbone is
actually used.
"""

from .base import BaseStockPredictor, NotFittedError, standardize_signal
from .data_loader import (
    load_ohlcv,
    make_features,
    synthetic_ohlcv,
    synthetic_panel,
    to_panel,
)
from .metrics import (
    WalkForwardSplitter,
    hit_ratio,
    ic_series,
    ic_summary,
    max_drawdown,
    sharpe_ratio,
    spearman_ic_series,
    total_return,
    turnover,
)
from .backtest import BacktestResult, run_walk_forward, signals_to_weights
from .registry import available_predictors, load_predictor, load_predictor_module

__all__ = [
    "BaseStockPredictor",
    "NotFittedError",
    "standardize_signal",
    "load_ohlcv",
    "load_pykrx",
    "load_yfinance",
    "make_features",
    "synthetic_ohlcv",
    "synthetic_panel",
    "to_panel",
    "WalkForwardSplitter",
    "hit_ratio",
    "ic_series",
    "ic_summary",
    "max_drawdown",
    "sharpe_ratio",
    "spearman_ic_series",
    "total_return",
    "turnover",
    "BacktestResult",
    "run_walk_forward",
    "signals_to_weights",
    "available_predictors",
    "load_predictor",
    "load_predictor_module",
]


def __getattr__(name):  # pragma: no cover - thin lazy re-export
    if name in ("load_pykrx", "load_yfinance"):
        from . import data_loader

        return getattr(data_loader, name)
    raise AttributeError(f"module 'core' has no attribute {name!r}")
