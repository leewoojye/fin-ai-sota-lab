"""Leakage-safe time-series splitting and the metric suite.

Nothing here is model specific.  The two hard rules enforced by this module:

1. **No look-ahead in the split.**  Every train date is strictly earlier than
   every test date, separated by an ``embargo`` of at least ``horizon`` trading
   days, because a label at ``t`` already contains the return of ``t+horizon``.
2. **No look-ahead in the metrics.**  IC / Rank IC are computed per date and
   averaged; Sharpe and drawdown use only realised, already-earned returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .base import DATE_LEVEL

TRADING_DAYS = 252


# ------------------------------------------------------------------- splitting
@dataclass(frozen=True)
class Split:
    """One walk-forward fold: train on the past, test on the next block."""

    index: int
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex

    @property
    def train_start(self) -> pd.Timestamp:
        return self.train_dates[0]

    @property
    def train_end(self) -> pd.Timestamp:
        return self.train_dates[-1]

    @property
    def test_start(self) -> pd.Timestamp:
        return self.test_dates[0]

    @property
    def test_end(self) -> pd.Timestamp:
        return self.test_dates[-1]

    @property
    def embargo_days(self) -> int:
        """Calendar gap in *trading* days between the last train and first test day."""

        return int(np.busday_count(self.train_end.date(), self.test_start.date())) - 1

    def as_dict(self) -> dict:
        return {
            "fold": self.index,
            "train": f"{self.train_start:%Y-%m-%d} .. {self.train_end:%Y-%m-%d}",
            "test": f"{self.test_start:%Y-%m-%d} .. {self.test_end:%Y-%m-%d}",
            "n_train": len(self.train_dates),
            "n_test": len(self.test_dates),
            "embargo_trading_days": self.embargo_days,
        }


class WalkForwardSplitter:
    """Rolling-origin (a.k.a. walk-forward) splitter with an explicit embargo.

    Example
    -------
    >>> splitter = WalkForwardSplitter(n_splits=4, min_train_size=252, embargo=5)
    >>> folds = splitter.split(prices.index.get_level_values("date").unique())
    >>> all(f.train_end < f.test_start for f in folds)
    True
    """

    def __init__(
        self,
        n_splits: int = 4,
        test_size: Optional[int] = None,
        min_train_size: int = 252,
        embargo: int = 1,
        expanding: bool = True,
    ) -> None:
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if min_train_size < 2:
            raise ValueError("min_train_size must be >= 2 trading days")
        if embargo < 0:
            raise ValueError("embargo must be >= 0 trading days")
        self.n_splits = int(n_splits)
        self.test_size = None if test_size is None else int(test_size)
        self.min_train_size = int(min_train_size)
        self.embargo = int(embargo)
        self.expanding = bool(expanding)

    # ------------------------------------------------------------------ split
    def split(self, dates: Iterable) -> List[Split]:
        unique = pd.DatetimeIndex(sorted(pd.to_datetime(list(dates)).unique()))
        n = len(unique)
        if n < self.min_train_size + self.embargo + 1:
            raise ValueError(
                f"not enough dates for {self.n_splits} folds: have {n}, need at least "
                f"{self.min_train_size + self.embargo + 1} "
                f"(min_train_size={self.min_train_size}, embargo={self.embargo})"
            )

        test_size = self.test_size
        if test_size is None:
            test_size = max(1, (n - self.min_train_size) // self.n_splits)
        if test_size < 1:
            raise ValueError("effective test_size is 0; provide more history")

        folds: List[Split] = []
        for i in range(self.n_splits):
            train_stop = self.min_train_size + i * test_size
            test_start = train_stop + self.embargo
            test_stop = min(n, test_start + test_size)
            if test_start >= n or test_stop <= test_start:
                break
            if self.expanding:
                train_slice = unique[:train_stop]
            else:
                train_slice = unique[max(0, train_stop - self.min_train_size) : train_stop]
            folds.append(
                Split(
                    index=i,
                    train_dates=pd.DatetimeIndex(train_slice),
                    test_dates=pd.DatetimeIndex(unique[test_start:test_stop]),
                )
            )

        if not folds:
            raise ValueError("no fold could be produced; increase the history window")
        self.assert_no_leakage(folds)
        return folds

    # -------------------------------------------------------------- validation
    @staticmethod
    def assert_no_leakage(folds: Sequence[Split], horizon: int = 1) -> None:
        """Raise ``AssertionError`` if any fold leaks future rows into training."""

        seen_test_dates: List[pd.Timestamp] = []
        for fold in folds:
            if len(fold.train_dates) == 0 or len(fold.test_dates) == 0:
                raise AssertionError(f"fold {fold.index} has an empty side")
            if not fold.train_dates.is_monotonic_increasing:
                raise AssertionError(f"fold {fold.index}: train dates are not sorted")
            if not fold.test_dates.is_monotonic_increasing:
                raise AssertionError(f"fold {fold.index}: test dates are not sorted")
            if fold.train_end >= fold.test_start:
                raise AssertionError(
                    f"fold {fold.index}: train end {fold.train_end:%Y-%m-%d} is not "
                    f"before test start {fold.test_start:%Y-%m-%d}"
                )
            gap = int(np.busday_count(fold.train_end.date(), fold.test_start.date())) - 1
            if gap < horizon:
                raise AssertionError(
                    f"fold {fold.index}: embargo of {gap} trading days is shorter than "
                    f"the label horizon ({horizon}); labels would overlap train and test"
                )
            if seen_test_dates and fold.test_start <= max(seen_test_dates):
                raise AssertionError(f"fold {fold.index}: test window overlaps a previous fold")
            seen_test_dates.extend(fold.test_dates)

    def n_splits_for(self, n_dates: int) -> int:  # pragma: no cover - convenience
        try:
            return len(self.split(pd.bdate_range("2000-01-03", periods=n_dates)))
        except ValueError:
            return 0


# ----------------------------------------------------------------- correlations
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return np.nan
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / denom) if denom > 0 else np.nan


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())


def ic_series(
    signal: pd.Series,
    realized: pd.Series,
    method: str = "pearson",
    min_names: int = 3,
) -> pd.Series:
    """Per-date cross-sectional information coefficient.

    Parameters
    ----------
    signal, realized : Series
        Both indexed by ``(date, ticker)``; ``realized`` is the forward return.
    method : {"pearson", "spearman"}
    min_names : int
        Dates with fewer than this many valid names are skipped (with two names
        a correlation is ``±1`` by construction and carries no information).

    Returns
    -------
    Series
        Indexed by date; empty when the panel has no usable cross-section.
    """

    if method not in ("pearson", "spearman"):
        raise ValueError("method must be 'pearson' or 'spearman'")
    frame = pd.DataFrame({"signal": signal, "realized": realized}).dropna()
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        return pd.Series(dtype=float, name=f"{method}_ic")

    corr = _pearson if method == "pearson" else _spearman
    out = {}
    for date, group in frame.groupby(level=DATE_LEVEL, sort=True):
        vals = group.droplevel(DATE_LEVEL)
        if len(vals) < min_names:
            continue
        out[date] = corr(
            vals["signal"].to_numpy(dtype=float), vals["realized"].to_numpy(dtype=float)
        )
    return pd.Series(out, dtype=float, name=f"{method}_ic").sort_index()


def spearman_ic_series(signal: pd.Series, realized: pd.Series, min_names: int = 3) -> pd.Series:
    return ic_series(signal, realized, method="spearman", min_names=min_names)


def ic_summary(ic: pd.Series, periods_per_year: int = TRADING_DAYS) -> dict:
    """Mean IC, IC standard deviation, ICIR and the positive-IC hit rate."""

    clean = pd.Series(ic).dropna()
    if clean.empty:
        return {"mean_ic": np.nan, "ic_std": np.nan, "ic_ir": np.nan, "ic_hit_rate": np.nan, "n_periods": 0}
    mean = float(clean.mean())
    std = float(clean.std(ddof=1)) if len(clean) > 1 else float("nan")
    ir = mean / std * np.sqrt(periods_per_year) if std and std > 0 else np.nan
    return {
        "mean_ic": mean,
        "ic_std": std,
        "ic_ir": float(ir) if np.isfinite(ir) else np.nan,
        "ic_hit_rate": float((clean > 0).mean()),
        "n_periods": int(clean.size),
    }


# --------------------------------------------------------------------- finance
def total_return(daily_returns: pd.Series) -> float:
    clean = pd.Series(daily_returns).dropna()
    if clean.empty:
        return np.nan
    return float(np.prod(1.0 + clean.to_numpy()) - 1.0)


def equity_curve(daily_returns: pd.Series, starting_value: float = 1.0) -> pd.Series:
    clean = pd.Series(daily_returns).fillna(0.0)
    return starting_value * (1.0 + clean).cumprod()


def annualized_return(daily_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    clean = pd.Series(daily_returns).dropna()
    if clean.empty:
        return np.nan
    curve = float(np.prod(1.0 + clean.to_numpy()))
    if curve <= 0:
        return -1.0
    return float(curve ** (periods_per_year / len(clean)) - 1.0)


def annualized_volatility(daily_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    clean = pd.Series(daily_returns).dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    daily_returns: pd.Series,
    periods_per_year: int = TRADING_DAYS,
    risk_free_rate: float = 0.0,
) -> float:
    """Annualised Sharpe of a daily return stream (risk-free given per year)."""

    clean = pd.Series(daily_returns).dropna()
    if len(clean) < 2:
        return np.nan
    excess = clean - risk_free_rate / periods_per_year
    std = excess.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        return np.nan
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def max_drawdown(daily_returns: pd.Series) -> float:
    """Maximum drawdown of the compounded curve, returned as a **negative** number."""

    clean = pd.Series(daily_returns).dropna()
    if clean.empty:
        return np.nan
    curve = equity_curve(clean)
    running_max = curve.cummax()
    drawdown = curve / running_max - 1.0
    return float(drawdown.min())


def calmar_ratio(daily_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    mdd = max_drawdown(daily_returns)
    ann = annualized_return(daily_returns, periods_per_year)
    if not np.isfinite(mdd) or mdd == 0 or not np.isfinite(ann):
        return np.nan
    return float(ann / abs(mdd))


def hit_ratio(signal: pd.Series, realized: pd.Series, neutral_band: float = 0.0) -> float:
    """Share of predictions whose sign matches the realised return's sign."""

    frame = pd.DataFrame({"signal": signal, "realized": realized}).dropna()
    frame = frame[(frame["signal"].abs() > neutral_band) & (frame["realized"].abs() > neutral_band)]
    if frame.empty:
        return np.nan
    agree = np.sign(frame["signal"]) == np.sign(frame["realized"])
    return float(agree.mean())


def turnover(weights: pd.DataFrame) -> pd.Series:
    """One-way turnover per date: ``0.5 * Σ|w_t - w_{t-1}|`` (first date vs. flat)."""

    if weights.empty:
        return pd.Series(dtype=float, name="turnover")
    w = weights.fillna(0.0).sort_index()
    previous = w.shift(1).fillna(0.0)
    return (0.5 * (w - previous).abs().sum(axis=1)).rename("turnover")


def transaction_cost_adjusted_return(
    daily_returns: pd.Series,
    weights: pd.DataFrame,
    cost_bps: float = 0.0,
) -> pd.Series:
    """Subtract ``cost_bps / 10_000 * turnover`` from the gross daily returns."""

    if cost_bps == 0 or weights.empty:
        return daily_returns.rename("net_return")
    costs = turnover(weights).reindex(daily_returns.index).fillna(0.0) * (cost_bps / 10_000.0)
    return (daily_returns - costs).rename("net_return")


def summarize_returns(
    daily_returns: pd.Series,
    periods_per_year: int = TRADING_DAYS,
    risk_free_rate: float = 0.0,
) -> dict:
    """Portfolio-level metrics for one return stream."""

    return {
        "total_return": total_return(daily_returns),
        "annual_return": annualized_return(daily_returns, periods_per_year),
        "annual_vol": annualized_volatility(daily_returns, periods_per_year),
        "sharpe": sharpe_ratio(daily_returns, periods_per_year, risk_free_rate),
        "mdd": max_drawdown(daily_returns),
        "calmar": calmar_ratio(daily_returns, periods_per_year),
        "positive_day_rate": float((pd.Series(daily_returns).dropna() > 0).mean()),
        "n_days": int(pd.Series(daily_returns).dropna().size),
    }
