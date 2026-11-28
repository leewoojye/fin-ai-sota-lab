"""Unit tests for the leakage-safe core and the whole benchmark path.

Run with either runner (no third-party test dependency)::

    python3 -m unittest discover -s tests -v
    python3 -m pytest tests -q          # if pytest is installed

The tests are the repository's correctness argument, so they check *invariants*
(a fold cannot see the future, features cannot peek, IC of a monotone signal is
1) rather than frozen numbers.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.backtest import run_walk_forward, signals_to_weights  # noqa: E402
from core.base import (  # noqa: E402
    BaseStockPredictor,
    NotFittedError,
    RidgeFallback,
    standardize_signal,
)
from core.data_loader import make_features, synthetic_ohlcv, synthetic_panel  # noqa: E402
from core.metrics import (  # noqa: E402
    Split,
    WalkForwardSplitter,
    hit_ratio,
    ic_series,
    ic_summary,
    max_drawdown,
    sharpe_ratio,
    total_return,
    transaction_cost_adjusted_return,
    turnover,
)
from core.registry import available_predictors, discover_modules  # noqa: E402


def _tiny_panel(n_days: int = 300, n_tickers: int = 8, seed: int = 11) -> pd.DataFrame:
    return synthetic_panel(n_days=n_days, n_tickers=n_tickers, seed=seed)


class TestSyntheticData(unittest.TestCase):
    def test_deterministic_and_consistent(self):
        a = synthetic_ohlcv(n_days=60, seed=3)
        b = synthetic_ohlcv(n_days=60, seed=3)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue((a["high"] >= a[["open", "close"]].max(axis=1)).all())
        self.assertTrue((a["low"] <= a[["open", "close"]].min(axis=1)).all())
        self.assertTrue((a[["open", "high", "low", "close"]] > 0).all().all())

    def test_panel_layout(self):
        panel = _tiny_panel(n_days=40, n_tickers=3)
        self.assertEqual(panel.index.names, ["date", "ticker"])
        self.assertEqual(set(panel.index.get_level_values("ticker")), {"SYN00", "SYN01", "SYN02"})


class TestSplitter(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2020-01-01", periods=400)

    def test_no_future_in_train(self):
        folds = WalkForwardSplitter(n_splits=4, min_train_size=200, embargo=2).split(self.dates)
        self.assertGreaterEqual(len(folds), 2)
        for fold in folds:
            self.assertLess(fold.train_end, fold.test_start)
            self.assertTrue(set(fold.train_dates).isdisjoint(set(fold.test_dates)))
        WalkForwardSplitter.assert_no_leakage(folds, horizon=2)

    def test_embargo_shorter_than_horizon_is_rejected(self):
        folds = WalkForwardSplitter(n_splits=2, min_train_size=100, embargo=1).split(self.dates)
        with self.assertRaises(AssertionError):
            WalkForwardSplitter.assert_no_leakage(folds, horizon=5)

    def test_manual_leaky_split_is_rejected(self):
        train = pd.bdate_range("2021-01-01", periods=10)
        test = pd.bdate_range("2021-01-08", periods=5)  # overlaps train
        leaky = Split(index=0, train_dates=train, test_dates=test)
        with self.assertRaises(AssertionError):
            WalkForwardSplitter.assert_no_leakage([leaky])

    def test_expanding_vs_rolling(self):
        expanding = WalkForwardSplitter(n_splits=3, min_train_size=100, embargo=1).split(self.dates)
        rolling = WalkForwardSplitter(
            n_splits=3, min_train_size=100, embargo=1, expanding=False
        ).split(self.dates)
        self.assertEqual(len(expanding[0].train_dates), len(rolling[0].train_dates))
        self.assertGreater(len(expanding[-1].train_dates), len(expanding[0].train_dates))
        self.assertEqual(len(rolling[-1].train_dates), len(rolling[0].train_dates))

    def test_too_little_history_raises(self):
        with self.assertRaises(ValueError):
            WalkForwardSplitter(n_splits=4, min_train_size=500, embargo=1).split(self.dates)


class TestMetrics(unittest.TestCase):
    def test_ic_perfect_and_inverted(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(["2021-01-04"]), ["A", "B", "C", "D"]], names=["date", "ticker"]
        )
        realized = pd.Series([-0.02, -0.01, 0.01, 0.02], index=index)
        signal = pd.Series([-2.0, -1.0, 1.0, 2.0], index=index)
        self.assertAlmostEqual(float(ic_series(signal, realized).iloc[0]), 1.0, places=10)
        self.assertAlmostEqual(float(ic_series(-signal, realized).iloc[0]), -1.0, places=10)

    def test_rank_ic_ignores_monotone_scale(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(["2021-01-04"]), ["A", "B", "C", "D"]], names=["date", "ticker"]
        )
        realized = pd.Series([-0.01, 0.0, 0.01, 0.03], index=index)
        signal = pd.Series([1.0, 2.0, 3.0, 100.0], index=index)
        rank_ic = ic_series(signal, realized, method="spearman")
        self.assertAlmostEqual(float(rank_ic.iloc[0]), 1.0, places=10)

    def test_ic_skips_thin_cross_sections(self):
        index = pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2021-01-04"), "A"), (pd.Timestamp("2021-01-05"), "A")],
            names=["date", "ticker"],
        )
        signal = pd.Series([1.0, 2.0], index=index)
        realized = pd.Series([0.01, 0.02], index=index)
        self.assertTrue(ic_series(signal, realized).empty)
        self.assertTrue(np.isnan(ic_summary(pd.Series(dtype=float))["mean_ic"]))

    def test_ic_summary(self):
        ic = pd.Series([0.05, 0.01, -0.02, 0.04])
        summary = ic_summary(ic)
        self.assertAlmostEqual(summary["mean_ic"], float(ic.mean()), places=12)
        self.assertEqual(summary["n_periods"], 4)
        self.assertAlmostEqual(summary["ic_hit_rate"], 0.75, places=12)

    def test_sharpe_matches_definition(self):
        returns = pd.Series([0.01, -0.005, 0.02, 0.0, 0.004])
        expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
        self.assertAlmostEqual(sharpe_ratio(returns), float(expected), places=10)
        self.assertTrue(np.isnan(sharpe_ratio(pd.Series([0.01, 0.01, 0.01]))))

    def test_max_drawdown(self):
        self.assertAlmostEqual(max_drawdown(pd.Series([0.1, -0.5, 0.2])), -0.5, places=12)
        self.assertAlmostEqual(max_drawdown(pd.Series([0.01, 0.02])), 0.0, places=12)

    def test_total_return_compounds(self):
        self.assertAlmostEqual(total_return(pd.Series([0.1, -0.1])), -0.01, places=12)

    def test_hit_ratio(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(["2021-01-04"]), ["A", "B", "C"]], names=["date", "ticker"]
        )
        signal = pd.Series([1.0, -1.0, 1.0], index=index)
        realized = pd.Series([0.01, -0.02, -0.01], index=index)
        self.assertAlmostEqual(hit_ratio(signal, realized), 2 / 3, places=12)

    def test_turnover_and_costs(self):
        index = pd.to_datetime(["2021-01-04", "2021-01-05"])
        weights = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=index, columns=["A", "B"])
        to = turnover(weights)
        self.assertAlmostEqual(float(to.iloc[0]), 0.5, places=12)
        self.assertAlmostEqual(float(to.iloc[1]), 1.0, places=12)

        gross = pd.Series([0.01, 0.01], index=index)
        net = transaction_cost_adjusted_return(gross, weights, cost_bps=10)
        self.assertAlmostEqual(float(net.iloc[0]), 0.01 - 0.0005, places=12)
        self.assertAlmostEqual(float(net.iloc[1]), 0.01 - 0.001, places=12)


class TestPanelAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = _tiny_panel(n_days=260, n_tickers=5)
        cls.features, cls.target = make_features(cls.panel, horizon=1)

    def test_shapes_align(self):
        self.assertGreater(len(self.features), 500)
        self.assertTrue(self.features.index.equals(self.target.index))
        self.assertFalse(self.features.isna().any().any())
        self.assertFalse(self.target.isna().any())

    def test_features_never_peek_forward(self):
        """Changing one day's close must not touch features dated before it."""

        panel = self.panel.copy()
        dates = panel.index.get_level_values("date").unique().sort_values()
        cut = dates[150]
        ticker = "SYN02"

        mutated = panel.copy()
        mask = (mutated.index.get_level_values("date") == cut) & (
            mutated.index.get_level_values("ticker") == ticker
        )
        for column in ("close", "high", "low", "open"):
            mutated.loc[mask, column] = mutated.loc[mask, column].to_numpy() * 3.0

        f_before, t_before = make_features(panel, horizon=1)
        f_after, t_after = make_features(mutated, horizon=1)

        early = f_before.index.get_level_values("date") < cut
        pd.testing.assert_frame_equal(f_before.loc[early], f_after.loc[early])

        # the label at `cut` uses the (now mutated) close as its denominator, so it
        # must change; the label strictly after the horizon must not
        late = t_after.index.get_level_values("date") == dates[155]
        pd.testing.assert_series_equal(t_before.loc[late], t_after.loc[late])

    def test_target_is_forward_return(self):
        panel = self.panel
        close = panel["close"].xs("SYN00", level="ticker")
        date = self.target.index.get_level_values("date")[40]
        expected = close.loc[date:].iloc[1] / close.loc[date] - 1.0
        got = self.target.loc[(date, "SYN00")]
        self.assertAlmostEqual(got, expected, places=12)


class TestSignalLayer(unittest.TestCase):
    def test_cross_sectional_standardisation(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(["2021-01-04"]), ["A", "B", "C"]], names=["date", "ticker"]
        )
        signal = standardize_signal(pd.Series([1.0, 2.0, 3.0], index=index))
        self.assertAlmostEqual(float(signal.mean()), 0.0, places=12)
        self.assertAlmostEqual(float(signal.std(ddof=1)), 1.0, places=12)

    def test_single_name_expanding_scaling_is_causal(self):
        dates = pd.bdate_range("2021-01-04", periods=40)
        index = pd.MultiIndex.from_arrays([dates, ["A"] * len(dates)], names=["date", "ticker"])
        values = pd.Series(np.linspace(0.0, 1.0, len(dates)) ** 2, index=index)
        full = standardize_signal(values)
        prefix = standardize_signal(values.iloc[:25])
        pd.testing.assert_series_equal(full.iloc[:25], prefix)

    def test_standardize_rejects_unknown_method(self):
        index = pd.MultiIndex.from_tuples([(pd.Timestamp("2021-01-04"), "A")], names=["date", "ticker"])
        with self.assertRaises(ValueError):
            standardize_signal(pd.Series([1.0], index=index), how="softmax")

    def test_weights_are_dollar_neutral_and_unit_gross(self):
        index = pd.MultiIndex.from_product(
            [pd.bdate_range("2021-01-04", periods=3), ["A", "B", "C", "D"]], names=["date", "ticker"]
        )
        signal = pd.Series(np.tile([-1.0, -0.5, 0.5, 1.0], 3), index=index)
        weights = signals_to_weights(signal)
        self.assertTrue(np.allclose(weights.sum(axis=1), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(weights.abs().sum(axis=1), 1.0, atol=1e-12))

    def test_long_only_has_no_short_leg(self):
        index = pd.MultiIndex.from_product(
            [pd.bdate_range("2021-01-04", periods=2), ["A", "B", "C"]], names=["date", "ticker"]
        )
        signal = pd.Series(np.tile([-2.0, 1.0, 2.0], 2), index=index)
        weights = signals_to_weights(signal, long_short=False)
        self.assertTrue((weights >= 0).all().all())

    def test_not_fitted_is_loud(self):
        class Dummy(BaseStockPredictor):
            name = "dummy"

            def fit(self, features, target):  # pragma: no cover - unused
                self._fitted = True
                return self

            def predict(self, features):  # pragma: no cover - unused
                return pd.Series(0.0, index=features.index)

        with self.assertRaises(NotFittedError):
            Dummy().predict_signal(pd.DataFrame())

    def test_ridge_fallback_is_deterministic(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
        y = 2.0 * X["a"] - X["b"] + rng.normal(scale=0.1, size=200)
        first = RidgeFallback(alpha=1e-6).fit(X, y).predict(X)
        second = RidgeFallback(alpha=1e-6).fit(X, y).predict(X)
        np.testing.assert_allclose(first.to_numpy(), second.to_numpy())
        self.assertGreater(first.corr(y), 0.9)


class TestModules(unittest.TestCase):
    def test_four_modules_discovered(self):
        names = [p.name for p in discover_modules(ROOT)]
        self.assertEqual(names, ["01_kronos", "02_master", "03_tsfm_baselines", "04_multimodal_rl"])

    def test_each_module_exposes_a_predictor(self):
        predictors = available_predictors(horizon=1, offline=True)
        self.assertEqual(len(predictors), 4)
        for name, predictor in predictors.items():
            self.assertIsInstance(predictor, BaseStockPredictor, msg=name)
            self.assertTrue(predictor.name)
            self.assertTrue(predictor.backend)

    def test_predict_returns_aligned_scores(self):
        features, target = make_features(_tiny_panel(n_days=200, n_tickers=6), horizon=1)
        cut = features.index.get_level_values("date").unique()[150]
        train = features.index.get_level_values("date") < cut
        test = features.index.get_level_values("date") >= cut

        for name, predictor in available_predictors(horizon=1, offline=True).items():
            with self.subTest(module=name):
                predictor.fit(features.loc[train], target.loc[train])
                signal = predictor.predict_signal(features.loc[test])
                self.assertEqual(len(signal), int(test.sum()))
                self.assertTrue(signal.index.isin(features.index).all())
                self.assertFalse(signal.isna().any(), msg=f"{name} produced NaN signals")


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.target = make_features(_tiny_panel(n_days=320, n_tickers=8), horizon=1)

    def test_walk_forward_runs_for_every_model(self):
        splitter = WalkForwardSplitter(n_splits=2, min_train_size=90, embargo=1)
        for name, predictor in available_predictors(horizon=1, offline=True).items():
            with self.subTest(module=name):
                result = run_walk_forward(
                    predictor, self.features, self.target, splitter=splitter, cost_bps=5.0
                )
                metrics = result.metrics
                self.assertEqual(len(result.folds), 2)
                self.assertGreater(metrics["n_days"], 0)
                self.assertTrue(np.isfinite(metrics["sharpe"]), msg=metrics)
                self.assertTrue(np.isfinite(metrics["mdd"]))
                self.assertLessEqual(metrics["mdd"], 0.0)
                if np.isfinite(metrics["mean_ic"]):
                    self.assertLessEqual(abs(metrics["mean_ic"]), 1.0)
                self.assertFalse(result.net_returns.isna().any())
                self.assertTrue((result.equity_curve > 0).all())
                self.assertAlmostEqual(
                    float(result.equity_curve.iloc[-1]),
                    float(np.prod(1.0 + result.net_returns.to_numpy())),
                    places=8,
                )

    def test_costs_reduce_returns(self):
        predictor = available_predictors(horizon=1, offline=True)["01_kronos"]
        splitter = WalkForwardSplitter(n_splits=2, min_train_size=90, embargo=1)
        free = run_walk_forward(predictor, self.features, self.target, splitter=splitter, cost_bps=0.0)
        costly = run_walk_forward(predictor, self.features, self.target, splitter=splitter, cost_bps=50.0)
        self.assertGreater(free.metrics["total_return"], costly.metrics["total_return"])

    def test_splitter_embargo_below_horizon_is_refused(self):
        splitter = WalkForwardSplitter(n_splits=2, min_train_size=90, embargo=0)
        predictor = available_predictors(horizon=3, offline=True)["03_tsfm_baselines"]
        with self.assertRaises(ValueError):
            run_walk_forward(predictor, self.features, self.target, splitter=splitter)


if __name__ == "__main__":
    unittest.main(verbosity=2)
