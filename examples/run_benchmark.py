#!/usr/bin/env python3
"""End-to-end walk-forward benchmark across every module in the lab.

Run it offline (default) – deterministic synthetic market, no network, no
optional dependencies::

    python3 examples/run_benchmark.py

Run it on real daily data through yfinance::

    python3 examples/run_benchmark.py --ticker AAPL MSFT NVDA AMD GOOGL --start 2018-01-01

Run it on Korean equities through pykrx (6-digit codes are routed automatically)::

    python3 examples/run_benchmark.py --ticker 005930 000660 035420 --start 2019-01-01

What it does
------------
1. Loads (or generates) an OHLCV panel and builds causal features + forward
   returns with :func:`core.data_loader.make_features`.
2. Splits the calendar into expanding walk-forward folds with an embargo equal
   to the label horizon (:class:`core.metrics.WalkForwardSplitter`).
3. Fits each predictor on train rows only, scores test rows, converts the
   standardized signal into dollar-neutral weights, applies transaction costs.
4. Prints IC, Rank IC, ICIR, Sharpe, max drawdown, hit rate, turnover per model
   and writes ``reports/benchmark_<timestamp>.csv`` / ``.json``.

Every row is an out-of-sample number.  Read the caveats at the bottom before
quoting any of it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allows `python examples/run_benchmark.py`
    sys.path.insert(0, str(REPO_ROOT))

from core.backtest import compare, run_walk_forward  # noqa: E402
from core.data_loader import (  # noqa: E402
    load_ohlcv,
    make_features,
    synthetic_panel,
    to_panel,
)
from core.metrics import WalkForwardSplitter  # noqa: E402
from core.registry import available_predictors  # noqa: E402

PCT_SIGNED = {"IC", "RankIC", "AnnRet", "Hit", "Turnover"}
PCT_PLAIN = {"MDD"}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", nargs="+", default=None, help="real tickers (yfinance/pykrx); default = synthetic")
    parser.add_argument("--start", default="2018-01-01", help="history start for real tickers")
    parser.add_argument("--days", type=int, default=756, help="synthetic trading days (default 756 ~ 3 years)")
    parser.add_argument("--tickers", type=int, default=12, help="synthetic universe size (default 12)")
    parser.add_argument("--horizon", type=int, default=1, help="label horizon in trading days (default 1)")
    parser.add_argument("--folds", type=int, default=4, help="walk-forward folds (default 4)")
    parser.add_argument("--min-train", type=int, default=0, help="min train days; 0 = max(60, 20*horizon)")
    parser.add_argument("--cost-bps", type=float, default=5.0, help="one-way cost in bps of turnover (default 5)")
    parser.add_argument("--top-k", type=int, default=0, help="keep only the k strongest names per side; 0 = all")
    parser.add_argument("--seed", type=int, default=7, help="synthetic generator seed")
    parser.add_argument("--offline", action="store_true", help="force dependency-free fallbacks (default)")
    parser.add_argument("--pretrained", action="store_true", help="let modules try their real backbone")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "reports"), help="where to write the CSV/JSON report")
    parser.add_argument("--quiet", action="store_true", help="only print the comparison table")
    return parser.parse_args(argv)


def build_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.Series, str]:
    if args.ticker:
        frames = {}
        for ticker in args.ticker:
            if not args.quiet:
                print(f"loading {ticker} ...", flush=True)
            frames[ticker] = load_ohlcv(ticker, start=args.start)
        panel = to_panel(frames)
        source = f"real ({len(frames)} tickers, {panel.index.get_level_values('date').min():%Y-%m-%d} .. "
        source += f"{panel.index.get_level_values('date').max():%Y-%m-%d})"
    else:
        panel = synthetic_panel(n_days=args.days, n_tickers=args.tickers, seed=args.seed)
        source = f"synthetic ({args.tickers} tickers x {args.days} days, seed={args.seed})"

    features, target = make_features(panel, horizon=args.horizon)
    return features, target, source


def format_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.columns:
        if column in PCT_SIGNED:
            display[column] = display[column].map(lambda v: f"{v:+.2%}" if pd.notna(v) else "n/a")
        elif column in PCT_PLAIN:
            display[column] = display[column].map(lambda v: f"{v:.2%}" if pd.notna(v) else "n/a")
        elif column in ("IC", "RankIC", "ICIR"):
            display[column] = display[column].map(lambda v: f"{v:+.4f}" if pd.notna(v) else "n/a")
        elif column in ("Sharpe",):
            display[column] = display[column].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "n/a")
        elif column in ("days",):
            display[column] = display[column].map(lambda v: f"{int(v)}")
    widths = {c: max(len(str(c)), *(len(str(v)) for v in display[c])) for c in display.columns}
    header = "  ".join(str(c).ljust(widths[c]) for c in display.columns)
    rule = "  ".join("-" * widths[c] for c in display.columns)
    rows = ["  ".join(str(v).ljust(widths[c]) for c, v in zip(display.columns, row)) for row in display.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def main(argv=None) -> int:
    args = parse_args(argv)
    np.random.seed(args.seed)

    if not args.quiet:
        print("=" * 78)
        print("fin-ai-sota-lab :: walk-forward benchmark")
        print("=" * 78)

    features, target, source = build_dataset(args)
    dates = features.index.get_level_values("date").unique()
    min_train = args.min_train or max(60, 20 * args.horizon)
    splitter = WalkForwardSplitter(
        n_splits=args.folds, min_train_size=min_train, embargo=args.horizon, expanding=True
    )
    folds = splitter.split(dates)

    if not args.quiet:
        print(f"data      : {source}")
        n_tickers = features.index.get_level_values("ticker").nunique()
        print(f"rows      : {len(features):,}  ({n_tickers} tickers)")
        if n_tickers < 3:
            print("            NOTE: cross-sectional IC needs >= 3 names for a date; with fewer"
                  " it is reported as n/a and a dollar-neutral book collapses to zero.")
        print(f"features  : {features.shape[1]} columns -> {', '.join(features.columns[:6])} ...")
        print(f"label     : forward {args.horizon}-day close-to-close return")
        print(f"folds     : {len(folds)} expanding, embargo={args.horizon}d, min_train={min_train}d")
        for fold in folds:
            print(f"            fold {fold.index}: train {fold.train_start:%Y-%m-%d}..{fold.train_end:%Y-%m-%d}"
                  f"  test {fold.test_start:%Y-%m-%d}..{fold.test_end:%Y-%m-%d}")
        print(f"costs     : {args.cost_bps:.1f} bps x one-way turnover")
        print()

    offline = not args.pretrained
    predictors = available_predictors(horizon=args.horizon, offline=offline)
    if not predictors:
        print("no model module found; expected 01_kronos/ ... 04_multimodal_rl/", file=sys.stderr)
        return 2

    results = []
    for name, predictor in predictors.items():
        if not args.quiet:
            print(f"[run] {name}: {predictor.name} (backend={predictor.backend})", flush=True)
        result = run_walk_forward(
            predictor,
            features,
            target,
            splitter=splitter,
            cost_bps=args.cost_bps,
            top_k=args.top_k or None,
        )
        results.append(result)
        if not args.quiet:
            print(result.as_text())
            print()

    table = compare(results)
    print("\n" + "=" * 78)
    print("Out-of-sample comparison (ranked by Rank IC)")
    print("=" * 78)
    print(format_table(table))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = out_dir / f"benchmark_{stamp}.csv"
    json_path = out_dir / f"benchmark_{stamp}.json"
    table.to_csv(csv_path, index=False)
    payload = {
        "generated_at_utc": stamp,
        "data": source,
        "config": vars(args),
        "models": [
            {
                **result.summary_row(),
                "notes": result.notes,
                "folds": [f.as_dict() for f in result.folds],
                "metrics": result.metrics,
            }
            for result in results
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    shown_csv = csv_path.relative_to(REPO_ROOT) if csv_path.is_relative_to(REPO_ROOT) else csv_path
    shown_json = json_path.relative_to(REPO_ROOT) if json_path.is_relative_to(REPO_ROOT) else json_path
    print(f"\nreport    : {shown_csv}")
    print(f"            {shown_json}")

    print(
        "\nCaveats\n"
        "  * Synthetic data is a single-factor market with a weak momentum echo; IC on it\n"
        "    says the plumbing works, nothing about real markets.\n"
        "  * Real-market IC of 0.02-0.05 per day is already respectable; anything above\n"
        "    ~0.15 out of sample usually means look-ahead leaked in.\n"
        "  * Labels are close-to-close; execution, borrow costs, slippage and market\n"
        "    impact are approximated by a single bps charge on turnover.\n"
        "  * Fallback backends (ridge/AR(1)) are baselines, not the papers' results.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
