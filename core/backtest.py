"""Vectorised walk-forward backtest connecting predictors to the metric suite.

The loop is deliberately boring and auditable:

    for each fold:  fit on train rows -> score test rows -> weights -> returns

Positions are formed from the close of date ``t`` and held for the next
``horizon`` trading days, so the daily series is indexed by the signal date and
its return is the forward return stored in ``target``.  Nothing is compounded
across folds twice, and no fold ever sees a row it trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .base import DATE_LEVEL, TICKER_LEVEL, BaseStockPredictor, validate_panel
from .metrics import (
    TRADING_DAYS,
    Split,
    WalkForwardSplitter,
    equity_curve,
    hit_ratio,
    ic_series,
    ic_summary,
    summarize_returns,
    transaction_cost_adjusted_return,
    turnover,
)


# ------------------------------------------------------------------- weighting
def signals_to_weights(
    signal: pd.Series,
    method: str = "zscore",
    top_k: Optional[int] = None,
    long_short: bool = True,
) -> pd.DataFrame:
    """Convert a standardized signal into portfolio weights (date x ticker).

    * ``method="zscore"`` keeps the (already standardized) signal magnitude,
      ``"rank"`` uses its within-date rank in ``[-1, 1]``, ``"equal"`` gives
      every selected name the same sign.
    * ``top_k`` keeps only the ``k`` strongest names per date (long and short
      if ``long_short``).
    * ``long_short=True`` demeans the cross-section (dollar neutral);
      otherwise negative signals are clipped to zero (long only).
    * Gross exposure is normalized to 1 so returns are per unit of capital.
    """

    wide = signal.unstack(TICKER_LEVEL).sort_index()
    if method == "rank":
        wide = wide.rank(axis=1, pct=True).mul(2.0).sub(1.0)
    elif method == "equal":
        wide = np.sign(wide)
    elif method != "zscore":
        raise ValueError("method must be 'zscore', 'rank' or 'equal'")

    if top_k is not None and top_k > 0:
        ranks = wide.rank(axis=1, ascending=False)
        if long_short:
            keep = (ranks <= top_k) | (wide.rank(axis=1, ascending=True) <= top_k)
        else:
            keep = ranks <= top_k
        wide = wide.where(keep)

    if long_short:
        wide = wide.sub(wide.mean(axis=1), axis=0)
    else:
        wide = wide.clip(lower=0.0)

    gross = wide.abs().sum(axis=1)
    wide = wide.div(gross.replace(0.0, np.nan), axis=0).fillna(0.0)
    return wide


def _portfolio_returns(weights: pd.DataFrame, realized: pd.DataFrame) -> pd.Series:
    aligned = realized.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    return (weights * aligned).sum(axis=1).rename("gross_return")


# ------------------------------------------------------------------- containers
@dataclass
class FoldResult:
    fold: int
    train_range: str
    test_range: str
    n_test_dates: int
    n_predictions: int
    metrics: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "fold": self.fold,
            "train": self.train_range,
            "test": self.test_range,
            "n_test_dates": self.n_test_dates,
            "n_predictions": self.n_predictions,
            **self.metrics,
        }


@dataclass
class BacktestResult:
    """Everything the benchmark needs about one model's out-of-sample run."""

    model: str
    backend: str
    metrics: Dict[str, float]
    gross_returns: pd.Series
    net_returns: pd.Series
    equity_curve: pd.Series
    ic: pd.Series
    rank_ic: pd.Series
    weights: pd.DataFrame
    folds: List[FoldResult]
    cost_bps: float = 0.0
    notes: str = ""

    # -------------------------------------------------------------- reporting
    def summary_row(self) -> dict:
        m = self.metrics
        return {
            "model": self.model,
            "backend": self.backend,
            "IC": m.get("mean_ic", np.nan),
            "RankIC": m.get("mean_rank_ic", np.nan),
            "ICIR": m.get("ic_ir", np.nan),
            "Sharpe": m.get("sharpe", np.nan),
            "MDD": m.get("mdd", np.nan),
            "AnnRet": m.get("annual_return", np.nan),
            "Hit": m.get("hit_ratio", np.nan),
            "Turnover": m.get("avg_turnover", np.nan),
            "days": m.get("n_days", 0),
        }

    def fold_table(self) -> pd.DataFrame:
        return pd.DataFrame([f.as_dict() for f in self.folds])

    def as_text(self) -> str:
        m = self.metrics
        lines = [
            f"{self.model}  [{self.backend}]",
            f"  OOS days            : {m.get('n_days', 0)}   folds: {len(self.folds)}",
            f"  IC / Rank IC        : {m.get('mean_ic', np.nan):.4f} / {m.get('mean_rank_ic', np.nan):.4f}"
            f"   (ICIR {m.get('ic_ir', np.nan):.2f})",
            f"  IC hit rate         : {m.get('ic_hit_rate', np.nan):.1%}"
            f"   prediction hit {m.get('hit_ratio', np.nan):.1%}",
            f"  Ann. return (net)   : {m.get('annual_return', np.nan):.2%}"
            f"   vol {m.get('annual_vol', np.nan):.2%}",
            f"  Sharpe / MDD        : {m.get('sharpe', np.nan):.2f} / {m.get('mdd', np.nan):.2%}",
            f"  Avg turnover        : {m.get('avg_turnover', np.nan):.2%}"
            f"   costs {self.cost_bps:.1f} bps",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.as_text()


# ------------------------------------------------------------------- backtest
def run_walk_forward(
    predictor: BaseStockPredictor,
    features: pd.DataFrame,
    target: pd.Series,
    splitter: Optional[WalkForwardSplitter] = None,
    cost_bps: float = 5.0,
    weighting: str = "zscore",
    top_k: Optional[int] = None,
    long_short: bool = True,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> BacktestResult:
    """Run the full walk-forward evaluation for one predictor.

    Parameters
    ----------
    predictor : BaseStockPredictor
        Re-instantiated semantics apply: the *same* object is refit on each
        fold so any state from a previous fold is overwritten.
    features, target : panel / series
        Output of :func:`core.data_loader.make_features`.
    splitter : WalkForwardSplitter, optional
        Defaults to 4 expanding folds with ``embargo=horizon``.
    cost_bps : float
        One-way transaction cost in basis points applied to turnover.
    """

    validate_panel(features)
    target = pd.to_numeric(target.reindex(features.index), errors="coerce")
    horizon = max(1, int(getattr(predictor, "horizon", 1)))

    if splitter is None:
        splitter = WalkForwardSplitter(
            n_splits=4,
            min_train_size=max(60, 20 * horizon),
            embargo=horizon,
            expanding=True,
        )
    else:
        if splitter.embargo < horizon:
            raise ValueError(
                f"splitter embargo ({splitter.embargo}) must be >= label horizon ({horizon})"
            )

    dates = features.index.get_level_values(DATE_LEVEL).unique()
    folds: List[Split] = splitter.split(dates)
    WalkForwardSplitter.assert_no_leakage(folds, horizon=horizon)

    date_level = features.index.get_level_values(DATE_LEVEL)
    signals: List[pd.Series] = []
    fold_results: List[FoldResult] = []

    for fold in folds:
        train_mask = date_level.isin(fold.train_dates)
        test_mask = date_level.isin(fold.test_dates)
        if not test_mask.any():
            continue

        X_train, y_train = features.loc[train_mask], target.loc[train_mask]
        X_test = features.loc[test_mask]
        y_test = target.loc[test_mask]

        if predictor.requires_training:
            predictor.fit(X_train, y_train)
        signal = predictor.predict_signal(X_test)
        signals.append(signal)

        weights = signals_to_weights(signal, method=weighting, top_k=top_k, long_short=long_short)
        realized = y_test.unstack(TICKER_LEVEL)
        gross = _portfolio_returns(weights, realized)
        net = transaction_cost_adjusted_return(gross, weights, cost_bps)

        ic = ic_series(signal, y_test)
        rank_ic = ic_series(signal, y_test, method="spearman")
        fold_metrics = summarize_returns(net, periods_per_year, risk_free_rate)
        fold_metrics.update(ic_summary(ic, periods_per_year))
        fold_metrics["mean_rank_ic"] = float(rank_ic.mean()) if len(rank_ic) else np.nan
        fold_metrics["hit_ratio"] = hit_ratio(signal, y_test)
        fold_metrics["avg_turnover"] = float(turnover(weights).mean())

        fold_results.append(
            FoldResult(
                fold=fold.index,
                train_range=f"{fold.train_start:%Y-%m-%d}..{fold.train_end:%Y-%m-%d}",
                test_range=f"{fold.test_start:%Y-%m-%d}..{fold.test_end:%Y-%m-%d}",
                n_test_dates=len(fold.test_dates),
                n_predictions=int(len(signal)),
                metrics={
                    k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in fold_metrics.items()
                },
            )
        )

    if not signals:
        raise RuntimeError(f"{predictor.name}: no fold produced any out-of-sample prediction")

    all_signal = pd.concat(signals).sort_index()
    all_signal = all_signal[~all_signal.index.duplicated(keep="first")]
    realized_all = target.loc[all_signal.index]

    # Rebuild the daily series per fold so turnover (and therefore costs) does
    # not jump across a split boundary where the book is re-opened from flat.
    fold_weights, gross_parts, net_parts = [], [], []
    for fold_signal in signals:
        w = signals_to_weights(fold_signal, method=weighting, top_k=top_k, long_short=long_short)
        r = target.loc[fold_signal.index].unstack(TICKER_LEVEL)
        g = _portfolio_returns(w, r)
        fold_weights.append(w)
        gross_parts.append(g)
        net_parts.append(transaction_cost_adjusted_return(g, w, cost_bps))
    weights = pd.concat(fold_weights).sort_index()
    weights = weights[~weights.index.duplicated(keep="first")]
    gross = pd.concat(gross_parts).sort_index()
    net = pd.concat(net_parts).sort_index()
    gross = gross[~gross.index.duplicated(keep="first")]
    net = net[~net.index.duplicated(keep="first")]

    ic = ic_series(all_signal, realized_all)
    rank_ic = ic_series(all_signal, realized_all, method="spearman")

    metrics: Dict[str, float] = summarize_returns(net, periods_per_year, risk_free_rate)
    metrics.update(ic_summary(ic, periods_per_year))
    metrics["mean_rank_ic"] = float(rank_ic.mean()) if len(rank_ic) else np.nan
    metrics["rank_ic_ir"] = ic_summary(rank_ic)["ic_ir"]
    metrics["hit_ratio"] = hit_ratio(all_signal, realized_all)
    metrics["avg_turnover"] = float(turnover(weights).mean())
    metrics["avg_gross_exposure"] = float(weights.abs().sum(axis=1).mean())
    metrics["n_predictions"] = int(all_signal.size)
    metrics["n_folds"] = len(fold_results)
    metrics["gross_total_return"] = float((1.0 + gross).prod() - 1.0)
    metrics["cost_drag"] = float(metrics["gross_total_return"] - metrics["total_return"])

    return BacktestResult(
        model=predictor.name,
        backend=getattr(predictor, "backend", "python"),
        metrics=metrics,
        gross_returns=gross,
        net_returns=net,
        equity_curve=equity_curve(net),
        ic=ic,
        rank_ic=rank_ic,
        weights=weights,
        folds=fold_results,
        cost_bps=float(cost_bps),
        notes=getattr(predictor, "notes", ""),
    )


def compare(results: Sequence[BacktestResult]) -> pd.DataFrame:
    """One-line-per-model comparison table across all SOTA modules."""

    frame = pd.DataFrame([r.summary_row() for r in results])
    return frame.sort_values("RankIC", ascending=False, na_position="last").reset_index(drop=True)
