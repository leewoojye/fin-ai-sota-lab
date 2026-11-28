"""Predictor interface shared by every model module in this lab.

Everything downstream (metrics, backtest, examples) talks to a model through
:class:`BaseStockPredictor`.  The contract is intentionally small:

* ``fit(features, target)`` sees *only* training rows chosen by a
  :class:`core.metrics.WalkForwardSplitter` – never the test window.
* ``predict(features)`` returns one number per ``(date, ticker)`` row:
  a *score* where larger means "expected to outperform".  It must never look
  past the row's own date (see ``tests/test_core.py::test_feature_causality``).
* ``predict_signal(features)`` turns those raw scores into the standardized,
  cross-sectionally comparable signal the backtester expects (``z-score`` or
  ``rank``).

The panel convention used throughout the lab:

    index = MultiIndex(["date", "ticker"])   # date is a ``DatetimeIndex`` level
    columns = feature columns (numeric)

so a single DataFrame row is one stock on one trading day.
"""

from __future__ import annotations

import abc
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

DATE_LEVEL = "date"
TICKER_LEVEL = "ticker"
INDEX_NAMES = (DATE_LEVEL, TICKER_LEVEL)


class NotFittedError(RuntimeError):
    """Raised when ``predict`` is called before ``fit``."""


def validate_panel(frame: pd.DataFrame, name: str = "features") -> pd.DataFrame:
    """Check that ``frame`` follows the lab's ``(date, ticker)`` panel layout."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas.DataFrame, got {type(frame)!r}")
    if frame.empty:
        raise ValueError(f"{name} is empty")
    if not isinstance(frame.index, pd.MultiIndex) or tuple(frame.index.names) != INDEX_NAMES:
        raise ValueError(
            f"{name} must have a MultiIndex named {INDEX_NAMES}; "
            f"got index.names={getattr(frame.index, 'names', None)!r}"
        )
    if not pd.api.types.is_datetime64_any_dtype(frame.index.get_level_values(DATE_LEVEL)):
        raise ValueError(f"{name}.index['{DATE_LEVEL}'] must be datetime-like")
    return frame


def _cross_sectional(frame: pd.Series, how: str) -> pd.Series:
    """Standardize within each date (the usual quant cross-section)."""

    grouped = frame.groupby(level=DATE_LEVEL, sort=False)
    if how == "rank":
        out = grouped.rank(pct=True)
        # map (0, 1] -> [-1, 1] so a rank signal is comparable to a z-score
        return 2.0 * out - 1.0
    mean = grouped.transform("mean")
    std = grouped.transform("std")
    return (frame - mean) / std.replace(0.0, np.nan)


def standardize_signal(scores: pd.Series, how: str = "zscore") -> pd.Series:
    """Standardize raw model scores into a comparable signal.

    With a real cross-section (``> 1`` ticker per date) the scaling is
    cross-sectional.  For single-asset panels it falls back to an *expanding*
    z-score so that scaling never peeks at future dates.

    Parameters
    ----------
    scores : Series
        Raw model output indexed by ``(date, ticker)``.
    how : {"zscore", "rank"}
        ``"zscore"`` divides by the cross-sectional standard deviation and
        clips to +/-3; ``"rank"`` maps the within-date rank into ``[-1, 1]``.
    """

    if how not in ("zscore", "rank"):
        raise ValueError("how must be 'zscore' or 'rank'")

    scores = scores.astype(float)
    scores = scores.replace([np.inf, -np.inf], np.nan)
    if scores.empty:
        return scores

    counts = scores.groupby(level=DATE_LEVEL).transform("size")
    multi = bool((counts > 1).any())

    if multi:
        signal = _cross_sectional(scores, how)
    else:
        # expanding standardisation: uses only data up to and including `t`
        grouped = scores.groupby(level=TICKER_LEVEL, sort=False)
        mean = grouped.transform(lambda s: s.expanding(min_periods=2).mean())
        std = grouped.transform(lambda s: s.expanding(min_periods=2).std())
        signal = (scores - mean) / std.replace(0.0, np.nan)

    if how == "zscore":
        signal = signal.clip(-3.0, 3.0)
    return signal


class BaseStockPredictor(abc.ABC):
    """Abstract base class for every SOTA/backtested stock predictor.

    Subclasses set at least ``name`` and implement :meth:`fit` / :meth:`predict`.
    Set ``requires_training = False`` for pure zero-shot forecasters.
    """

    #: human readable model name shown in benchmark tables
    name: str = "base"
    #: which implementation actually runs, e.g. ``"kronos"`` or ``"ridge-fallback"``
    backend: str = "python"
    #: whether ``fit`` has to be called before ``predict``
    requires_training: bool = True
    #: free-form notes surfaced by ``describe()``
    notes: str = ""

    def __init__(self, horizon: int = 1, random_state: int = 0) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.horizon = int(horizon)
        self.random_state = int(random_state)
        self._fitted = False
        self._train_index: Optional[pd.MultiIndex] = None

    # ------------------------------------------------------------------ hooks
    @classmethod
    def is_available(cls) -> bool:
        """Whether the optional dependencies of the real backbone are installed."""

        return True

    @abc.abstractmethod
    def fit(self, features: pd.DataFrame, target: pd.Series) -> "BaseStockPredictor":
        """Fit on training rows only and return ``self``."""

    @abc.abstractmethod
    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Return raw scores (higher = more bullish) for ``features`` rows."""

    # --------------------------------------------------------------- helpers
    def predict_signal(self, features: pd.DataFrame, how: str = "zscore") -> pd.Series:
        """Standardized signal – what the backtester and metrics consume."""

        self._check_fitted()
        scores = self.predict(features)
        validate_panel(
            scores.to_frame("score"), name=f"{self.name}.predict output"
        )
        return standardize_signal(scores, how=how)

    def fit_predict(
        self, features: pd.DataFrame, target: pd.Series, how: str = "zscore"
    ) -> pd.Series:
        """Convenience: ``fit`` then ``predict_signal`` on the same rows."""

        return self.fit(features, target).predict_signal(features, how=how)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "backend": self.backend,
            "available": bool(self.is_available()),
            "requires_training": self.requires_training,
            "horizon": self.horizon,
            "notes": self.notes,
        }

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"{type(self).__name__}(name={self.name!r}, backend={self.backend!r})"

    # ------------------------------------------------------- shared utilities
    def _check_fitted(self) -> None:
        if self.requires_training and not self._fitted:
            raise NotFittedError(
                f"{type(self).__name__}.predict called before fit(); "
                "call fit(train_features, train_target) first"
            )

    def _memory_warning(self, features: pd.DataFrame) -> None:
        """Warn (not fail) when predicting rows seen during training.

        A cheap guard against accidental in-sample scores leaking into the
        walk-forward evaluation.
        """

        if self._train_index is None or features.empty:
            return
        overlap = features.index.isin(self._train_index)
        if overlap.any():
            import warnings

            warnings.warn(
                f"{self.name}: {int(overlap.sum())} of {len(overlap)} predicted rows "
                "were also in the training window (in-sample score)",
                RuntimeWarning,
                stacklevel=3,
            )

    @staticmethod
    def _as_frame(features: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        validate_panel(features)
        frame = features.select_dtypes(include=[np.number]) if columns is None else features[list(columns)]
        return frame.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _numeric_columns(features: pd.DataFrame) -> list[str]:
        return list(features.select_dtypes(include=[np.number]).columns)

    def __getstate__(self):  # pragma: no cover - pickling support
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):  # pragma: no cover
        self.__dict__.update(state)


class RidgeFallback:
    """Tiny closed-form ridge regression used by the offline skeletons.

    ``numpy`` only, no learning-rate tuning: ``w = (XᵀX + λI)⁻¹ Xᵀy`` computed on
    standardized features.  It exists so every module has a *runnable*, honest
    stand-in whose numbers can be compared until the real backbone is wired in.

    This class is deliberately not a :class:`BaseStockPredictor`; modules
    compose it inside their own ``fit``/``predict`` so they can keep their
    module-specific feature set and masking rules.
    """

    def __init__(self, alpha: float = 1.0, clip: float = 5.0) -> None:
        self.alpha = float(alpha)
        self.clip = float(clip)
        self._w: Optional[np.ndarray] = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._columns: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeFallback":
        X = X.apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(y, errors="coerce")
        mask = y.notna() & X.notna().all(axis=1)
        X = X.loc[mask]
        y = y.loc[mask]
        if len(X) < len(X.columns) + 1:
            raise ValueError("not enough rows to fit the fallback regression")

        self._columns = list(X.columns)
        values = X.to_numpy(dtype=np.float64)
        self._mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std == 0.0] = 1.0
        self._std = std
        Z = (values - self._mean) / self._std

        yv = y.to_numpy(dtype=np.float64)
        yv = yv - yv.mean()
        # ridge on standardized features with an unpenalised intercept handled
        # by centering the target
        gram = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self._w = np.linalg.solve(gram, Z.T @ yv)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self._w is None:
            raise NotFittedError("RidgeFallback.predict called before fit()")
        frame = X.loc[:, self._columns].apply(pd.to_numeric, errors="coerce")
        frame = frame.fillna(0.0)
        Z = (frame.to_numpy(dtype=np.float64) - self._mean) / self._std
        out = Z @ self._w
        out = np.clip(out, -self.clip, self.clip)
        return pd.Series(out, index=X.index, name="score")


def ensure_signal_index(scores: Iterable[float], index: pd.MultiIndex) -> pd.Series:
    """Wrap a raw array into a Series with the panel index (validated)."""

    series = pd.Series(list(scores), index=index, dtype=float, name="score")
    validate_panel(series.to_frame(), name="scores")
    return series
