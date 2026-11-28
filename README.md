# fin-ai-sota-lab

**A leakage-safe research harness for financial AI, with runnable adapters for four SOTA axes.**

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![tests](https://img.shields.io/badge/tests-32%20passing-brightgreen)
![core deps](https://img.shields.io/badge/core%20deps-numpy%20%2B%20pandas-lightgrey)
![license](https://img.shields.io/badge/license-MIT-green)

Stock prediction papers are easy to read and hard to compare: every one ships its
own data pipeline, its own splitter, its own metric. This repository puts a
**single honest evaluation core** under four families of models, so the only
thing that changes between rows of the results table is the model.

* One data contract — a long `(date, ticker)` OHLCV panel.
* One splitter — expanding walk-forward with an embargo equal to the label horizon.
* One set of metrics — IC, Rank IC, ICIR, Sharpe, max drawdown, hit rate, turnover,
  cost-adjusted return.
* One adapter interface — `BaseStockPredictor.fit / predict / predict_signal`.

Every module also runs **offline**: with no GPU, no weights and no network, each
adapter falls back to a dependency-free baseline so the pipeline can be executed
and tested end to end. The `backend` column in every result says which of the two
actually ran, because a fallback is not the paper's number.

**Contents**

1. [Architecture](#architecture)
2. [The four SOTA axes](#the-four-sota-axes)
3. [Repository layout](#repository-layout)
4. [Installation](#installation)
5. [Running experiments](#running-experiments)
6. [Experimental guidelines](#experimental-guidelines)
7. [The leakage contract](#the-leakage-contract)
8. [Metric definitions](#metric-definitions)
9. [Adding a new SOTA module](#adding-a-new-sota-module)
10. [Troubleshooting](#troubleshooting)
11. [Research caveats](#research-caveats)
12. [References & sources](#references--sources)
13. [License and disclaimer](#license-and-disclaimer)

---

## Architecture

```
                       ┌──────────────────────────────────────────────┐
                       │  core/  (numpy + pandas only, no torch)      │
                       │                                              │
  yfinance / pykrx ───▶│  data_loader.py   panel -> causal features    │
  synthetic panel ────▶│                   + forward-return labels     │
                       │                                              │
                       │  metrics.py       WalkForwardSplitter        │
                       │                   (embargo >= horizon)       │
                       │                   IC / RankIC / Sharpe / MDD │
                       │                                              │
                       │  backtest.py      signals -> weights -> cost │
                       │  base.py          BaseStockPredictor         │
                       │  registry.py      discovers 0X_*/predictor   │
                       └───────────────┬──────────────────────────────┘
                                       │  fit(train) / predict(test)
        ┌──────────────────┬───────────┴────────────┬───────────────────────┐
        ▼                  ▼                        ▼                       ▼
  01_kronos          02_master              03_tsfm_baselines       04_multimodal_rl
  K-line FM          Market-guided          TimesFM / Chronos /     FinGPT sentiment
  (AAAI 2026)        stock Transformer      PatchTST               x FinRL policy
                     (AAAI 2024)            (ICML'24 / TMLR'24     (arXiv 2306.06031
                                             / ICLR'23)              / arXiv 2011.09607)
        │                  │                        │                       │
        └──────────────────┴────────────┬───────────┴───────────────────────┘
                                        ▼
                        examples/run_benchmark.py
                        → per-model IC · RankIC · Sharpe · MDD · turnover
```

Mermaid version (renders on GitHub):

```mermaid
flowchart LR
    A[yfinance / pykrx / synthetic] --> B[core.data_loader<br/>causal features + forward labels]
    B --> C[core.metrics<br/>WalkForwardSplitter + metrics]
    C --> D[core.backtest<br/>signals → weights → costs]
    E[01_kronos<br/>Kronos] --> D
    F[02_master<br/>MASTER] --> D
    G[03_tsfm_baselines<br/>TimesFM · Chronos · PatchTST] --> D
    H[04_multimodal_rl<br/>FinGPT × FinRL] --> D
    D --> I[examples/run_benchmark.py<br/>IC · RankIC · Sharpe · MDD]
```

The data flow in one sentence: `load_ohlcv` → `to_panel` → `make_features`
(causal features + forward label, **18 columns**) → `WalkForwardSplitter`
(embargo = horizon) → adapter `fit`/`predict` → `signals_to_weights` →
`transaction_cost_adjusted_return` → `ic_series` / `summarize_returns`.

---

## The four SOTA axes

| # | Family | Paper & venue | Official code | Key idea | Strengths | Limits |
|---|--------|---------------|---------------|----------|-----------|--------|
| 01 | **Kronos** | *Kronos: A Foundation Model for the Language of Financial Markets* — **AAAI 2026** ([arXiv:2508.02739](https://arxiv.org/abs/2508.02739)) | [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) (MIT) | Two stages: a hierarchical discrete tokenizer turns OHLCV bars into tokens, then a decoder-only Transformer is pre-trained on those token streams (12B records, 45+ exchanges); forecasting = autoregressive sampling with `T`, `top_p`, `sample_count` | Pretrained on K-lines rather than generic series; one backbone for forecasting, imputation, generation; small checkpoints (4.1M–102.3M) run on CPU | Generative sampling is stochastic and slow per date×ticker; needs a K-line context (raw OHLCV), not tabular factors; univariate, so cross-sectional ranking must be built outside the model |
| 02 | **MASTER** | *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting* — **AAAI 2024** ([doi:10.1609/aaai.v38i1.27767](https://doi.org/10.1609/aaai.v38i1.27767), [arXiv:2312.15235](https://arxiv.org/abs/2312.15235)) | [SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER) (MIT) | Market state gates the 158 stock factors (`d·softmax(Wm/β)`), then intra-stock temporal attention → inter-stock cross-sectional attention → temporal aggregation → one score per stock | Natively cross-sectional (what IC actually measures); explicit regime conditioning; strong CSI300/CSI800 baselines with published checkpoints | Built around a fixed 222-column Qlib data layout (158 factors + 63 market + label); dates are strictly daily and CSI-specific; attention over N stocks per date costs O(N²) |
| 03 | **TSFM baselines** | *A decoder-only foundation model for time-series forecasting* — **ICML 2024** ([arXiv:2310.10688](https://arxiv.org/abs/2310.10688)); *Chronos: Learning the Language of Time Series* — **TMLR 2024** ([arXiv:2403.07815](https://arxiv.org/abs/2403.07815)); *A Time Series is Worth 64 Words* (PatchTST) — **ICLR 2023** ([arXiv:2211.14730](https://arxiv.org/abs/2211.14730)) | [google-research/timesfm](https://github.com/google-research/timesfm) (Apache-2.0), [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) (Apache-2.0), [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) (Apache-2.0) | Input/output patching + decoder-only Transformer (TimesFM); value tokenization into a LM vocabulary, or direct quantile heads over patches (Chronos / Chronos-Bolt); patching + channel independence (PatchTST) | Zero-shot, well maintained, strong quantile forecasts; the baseline any finance-specific claim has to beat; cheap to deploy | Trained on generic series — no cross-sectional structure, no factor knowledge, no cost model; univariate forecasts must be converted into relative scores; market non-stationarity is out of distribution |
| 04 | **Multimodal + RL** | *FinGPT: Open-Source Financial Large Language Models* — **IJCAI 2023 FinLLM** ([arXiv:2306.06031](https://arxiv.org/abs/2306.06031)); *FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading* — **ICAIF 2020 workshop** ([arXiv:2011.09607](https://arxiv.org/abs/2011.09607)) | [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) (MIT), [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) (MIT) | Text channel: instruction-tuned financial LLMs score news/filings. Policy channel: gym-style market env + PPO/A2C/SAC agents emit target weights | Brings information prices do not contain (news, filings) and an explicit position-sizing / cost-aware objective | Two heavy stacks to keep in sync; LLM latency and cost per decision; RL reward hacking, regime overfit and reproducibility issues; FinRL's production line has moved to FinRL-X / FinRL-Trading |

`02_master/master_torch.py` is a compact re-implementation of MASTER's encoder
(Gate, TAttention, SAttention, TemporalAttention) adapted from the authors' MIT
code; attribution is kept in the file header. Everything else in this repository
is written from scratch against the papers' descriptions and the public APIs
listed above. Full citations, checkpoints and licenses: [References & sources](#references--sources).

Per-module detail — architecture diagram, how to install and run the real
backbone, what the fallback is, practical notes:
[`01_kronos/README.md`](01_kronos/README.md) ·
[`02_master/README.md`](02_master/README.md) ·
[`03_tsfm_baselines/README.md`](03_tsfm_baselines/README.md) ·
[`04_multimodal_rl/README.md`](04_multimodal_rl/README.md)

---

## Repository layout

```
fin-ai-sota-lab/
├── core/                     # shared framework (numpy + pandas only)
│   ├── base.py               # BaseStockPredictor, signal standardisation, ridge fallback
│   ├── data_loader.py        # yfinance / pykrx / synthetic panel, causal features
│   ├── metrics.py            # WalkForwardSplitter, IC, RankIC, Sharpe, MDD, turnover
│   ├── backtest.py           # walk-forward engine, weight construction, cost model
│   └── registry.py           # discovers 0X_*/predictor.py modules
├── 01_kronos/                # predictor.py  (K-line foundation model)    -> 01_kronos/README.md
├── 02_master/                # predictor.py + master_torch.py (MASTER)   -> 02_master/README.md
├── 03_tsfm_baselines/        # predictor.py  (TimesFM/Chronos/PatchTST)  -> 03_tsfm_baselines/README.md
├── 04_multimodal_rl/         # predictor.py  (FinGPT × FinRL)            -> 04_multimodal_rl/README.md
├── examples/run_benchmark.py # end-to-end runnable benchmark
├── tests/test_core.py        # 32 unit/integration tests
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

The numbered directories are not importable packages (a Python identifier cannot
start with a digit). `core.registry` loads each `predictor.py` by path, so adding
paper 05 is: create `05_yourmodel/predictor.py`, subclass `BaseStockPredictor`,
export `PREDICTOR = YourPredictor` — no registration list to edit.

---

## Installation

### Requirements

| Item | Value | Notes |
|------|-------|-------|
| Python | **3.10+** (`pyproject.toml: requires-python`) | developed and tested on CPython 3.12 |
| Core dependencies | `numpy>=1.23`, `pandas>=2.0` | everything in `core/`, `examples/`, `tests/` |
| Network | not needed for the offline path | required only for `--ticker` and for downloading weights |
| GPU | optional | only the MLX/torch backbones benefit; CPU is enough for the fallbacks and for Kronos-mini/small |

`core/` imports **nothing** from `torch`, `yfinance` or `pykrx` at module load
time: every optional dependency is imported lazily inside the function that uses
it. That is why a fresh `pip install -e .` is enough to run the benchmark and
the test suite.

### Step by step

```bash
# 1. clone
git clone https://github.com/leewoojye/fin-ai-sota-lab.git
cd fin-ai-sota-lab

# 2. (recommended) an isolated environment
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. editable install of the core only (numpy + pandas)
pip install -e .

# 4. verify: 32 tests, ~2 s, no network
python3 -m unittest discover -s tests
```

If you prefer not to install the package, run everything from the repository
root — `examples/run_benchmark.py` and `tests/test_core.py` already insert the
repository root on `sys.path`, and `core.registry` inserts it again before
loading a module by path. `pip install -e .` is what makes `import core` work
from any other working directory.

### Optional extras

Every heavy stack is behind an extra, so you only pay for the axis you run.

| Extra | Installs | Needed for | Notes |
|-------|----------|-----------|-------|
| *(none)* | numpy, pandas | `core/`, `examples/`, `tests/`, all fallbacks | the default, fully offline |
| `data` | `yfinance>=0.2.40`, `pykrx>=1.0.45` | `--ticker` real-market runs | both fetch over the network |
| `kronos` | `torch>=2.1`, `huggingface_hub`, `einops`, `safetensors` | `01_kronos` pretrained path | **plus** a clone of the official repo on `PYTHONPATH` (see below) |
| `master` | `torch>=2.1` | `02_master` with `use_torch_model=True` | the gated-ridge proxy needs nothing |
| `tsfm` | `torch>=2.1`, `timesfm>=1.3`, `chronos-forecasting>=2.0` | TimesFM / Chronos backbones | |
| `patchtst` | `torch>=2.1`, `neuralforecast>=1.7` | PatchTST via NeuralForecast | NeuralForecast ≥ 3.3.1 requires Python ≥ 3.11; on 3.10 pin `neuralforecast<3.3.1` |
| `fingpt` | `torch`, `transformers>=4.40`, `peft`, `accelerate` | FinGPT sentiment scoring | checkpoints are LoRA adapters — the matching base model is downloaded too |
| `finrl` | `finrl>=0.3.7`, `stable-baselines3>=2.2`, `gymnasium>=0.29` | running an actual RL policy | FinRL itself has its own large dependency tree |
| `dev` | `pytest>=8.0` | `pytest tests -q` | the unittest runner needs nothing |
| `all` | data + a broad torch/transformers set | convenience only | does **not** include `timesfm`, `chronos-forecasting`, `finrl` — install those explicitly |

```bash
pip install -e '.[data]'                    # real prices
pip install -e '.[master]'                  # torch encoder for MASTER
pip install -e '.[tsfm]'                    # TimesFM + Chronos
pip install -e '.[data,tsfm,dev]'           # combine freely
```

### The Kronos backbone is a repository, not a package

Kronos ships as a GitHub project that exposes a top-level `model` package. The
adapter imports `model` lazily, so it must be importable:

```bash
git clone https://github.com/shiyu-coder/Kronos /opt/Kronos
pip install -r /opt/Kronos/requirements.txt
export PYTHONPATH=/opt/Kronos:$PYTHONPATH       # makes `import model` work
pip install -e '.[kronos]'                      # torch, hub, einops, safetensors
```

Weights download from the Hugging Face Hub on first use and are cached in
`~/.cache/huggingface` (override with `HF_HOME`). Sizes for the open
checkpoints are small enough for CPU:

| Checkpoint | Context | Params | License |
|------------|---------|--------|---------|
| `NeoQuasar/Kronos-mini` (+ `Kronos-Tokenizer-2k`) | 2048 | 4.1M | MIT |
| `NeoQuasar/Kronos-small` (+ `Kronos-Tokenizer-base`) | 512 | 24.7M | MIT |
| `NeoQuasar/Kronos-base` (+ `Kronos-Tokenizer-base`) | 512 | 102.3M | MIT |

On a locked-down machine (no egress, no proxy) the pretrained paths cannot
download; that is exactly the case the fallbacks exist for.

---

## Running experiments

### 1. Offline smoke test (do this first)

```bash
python3 examples/run_benchmark.py
```

* Deterministic synthetic market: 12 tickers × 756 business days, seed 7.
* No network, no optional dependency, **~4 s** on a laptop CPU.
* Trains/scores all four modules over 4 expanding folds and writes
  `reports/benchmark_<UTC timestamp>.csv` and `.json`.

Expected output (same numbers, reformatted for the README; a mismatch means your
environment differs — check `pandas`/`numpy` versions):

```
model                                          backend       IC      RankIC  ICIR    Sharpe  MDD      AnnRet   Hit      Turnover  days
---------------------------------------------  ------------  ------  ------  ------  ------  -------  -------  -------  --------  ----
TSFM baselines (TimesFM / Chronos / PatchTST)  ar1-fallback  +4.66%  +4.46%  +2.49   +1.32   -8.61%   +11.74%  +51.82%  +67.96%   672
MASTER (AAAI 2024)                             gated-ridge   +2.71%  +2.26%  +1.38   +0.66   -10.83%  +5.81%   +51.08%  +39.14%   672
FinGPT x FinRL (multimodal, RL policy)         ridge-policy  +2.71%  +2.17%  +1.37   +0.72   -10.21%  +6.45%   +51.18%  +37.23%   672
Kronos (AAAI 2026)                             ridge-kline   +2.20%  +2.15%  +1.11   +0.53   -11.32%  +4.58%   +50.91%  +40.65%   672
```

**Read this as a plumbing check, not a leaderboard.** The synthetic generator
contains a weak AR(1)/momentum echo, which is exactly what the AR(1) fallback
models, so it wins; every `backend` here is a fallback baseline, not the paper's
model. Rerun with real data and the real weights for real numbers.

Useful variations on the same command:

```bash
# 3 folds, 5-day horizon, 3 names per side, 10 bps one-way costs, bigger universe
python3 examples/run_benchmark.py --horizon 5 --folds 3 --top-k 3 --cost-bps 10 --tickers 40

# show only the comparison table (no per-model report blocks)
python3 examples/run_benchmark.py --quiet

# write the report somewhere else
python3 examples/run_benchmark.py --out-dir /tmp/bench
```

### 2. Real US / global data (`yfinance`)

```bash
pip install -e '.[data]'
python3 examples/run_benchmark.py --ticker AAPL MSFT NVDA AMD GOOGL --start 2018-01-01
```

* Prices come from Yahoo through `yfinance` with `auto_adjust=True`, so splits
  and dividends are already adjusted (and therefore retroactive — see
  [the leakage contract](#the-leakage-contract)).
* `--start` is inclusive and the loader always runs to today; a shorter start
  leaves fewer folds, because the splitter needs
  `min_train_size + embargo + 1` dates.
* Symbols with a suffix work unchanged: `BRK-B`, `005930.KS`, `BTC-USD`.

### 3. Korean equities (`pykrx`)

```bash
pip install -e '.[data]'
python3 examples/run_benchmark.py --ticker 005930 000660 035420 --start 2019-01-01
```

* `load_ohlcv(ticker, source="auto")` routes a **6-digit numeric code** to
  `pykrx` and everything else to `yfinance`; pass `source="pykrx"` to force it.
* `pykrx` returns Korean column names (`시가/고가/저가/종가/거래량/거래대금`); the
  loader maps them to `open/high/low/close/volume` and keeps only those five.
* `pykrx` scrapes KRX over HTTP: it needs a live network and rate-limits
  aggressive loops. Fetch once, cache the panel to parquet, and reuse it —
  `reports/` and `data/` are git-ignored for exactly this reason.
* Korean trading calendars include days the US does not; do not mix KRX and US
  tickers in one run, or the panel will contain holes on the other market's
  holidays (the features tolerate it, the cross-section quality does not).

### 4. `--pretrained`: what the flag does and does not do

```bash
pip install -e '.[master]'
python3 examples/run_benchmark.py --pretrained --ticker AAPL MSFT NVDA AMD GOOGL --start 2018-01-01
```

`--pretrained` flips `use_pretrained=True` on every module, but the benchmark
only feeds *tabular features* to the adapters, and three of the four need more
than that:

| Module | With `--pretrained` from the CLI | To actually run the real model |
|--------|----------------------------------|--------------------------------|
| `01_kronos` | warns `needs kline=<OHLCV panel>` and keeps the ridge fallback | call it from Python with `kline=panel` (below) |
| `02_master` | **works**: builds `master_torch.MASTER` and trains it per fold (`backend="torch-master"`) | nothing else; needs `torch` |
| `03_tsfm_baselines` | stays `ar1-fallback`, because the CLI leaves `model="ar1"` | pass `model="timesfm"`/`"chronos"`/`"patchtst"` **and** `kline=panel` |
| `04_multimodal_rl` | stays `ridge-policy` (no headlines, no LLM) | `attach_headlines(df)` + `use_fingpt=True`, or `attach_sentiment(series)` |

So the CLI flag is a MASTER-torch switch plus a warning generator. The honest way
to run a foundation model is the Python API:

```python
from core.data_loader import load_ohlcv, make_features, to_panel
from core.metrics import WalkForwardSplitter
from core.backtest import run_walk_forward
from core.registry import load_predictor

tickers = ["AAPL", "MSFT", "NVDA", "AMD", "GOOGL", "META", "AMZN", "TSLA"]
panel = to_panel({t: load_ohlcv(t, "2018-01-01") for t in tickers})
X, y = make_features(panel, horizon=5)

splitter = WalkForwardSplitter(n_splits=4, min_train_size=252, embargo=5)

# Kronos: raw bars are the context, lookback is clamped to max_context=512
kronos = load_predictor("01_kronos", horizon=5, use_pretrained=True,
                        kline=panel, lookback=400, sample_count=5,
                        max_inference_dates=60, device="cpu")
print(run_walk_forward(kronos, X, y, splitter=splitter, cost_bps=10).as_text())

# TimesFM / Chronos / PatchTST: pick the backbone *and* attach closes
tsfm = load_predictor("03_tsfm_baselines", horizon=5, model="chronos",
                      use_pretrained=True, kline=panel, max_inference_dates=60)
print(run_walk_forward(tsfm, X, y, splitter=splitter, cost_bps=10).as_text())
```

Two practical constants of the pretrained paths:

* **`max_inference_dates` (default 60)** evenly strides the test dates. One
  forecast per date × ticker is the cost unit; with 8 tickers and 200 test dates
  a full sweep is 1,600 model calls. Start at 60, raise it when you trust the
  signal, and report how many dates the IC is averaged over.
* **`sample_count`** averages several sampled trajectories per call (Kronos
  only). Sampling variance dominates IC when the date count is small; average
  over samples *and* over folds.

### 5. CLI reference

| Flag | Default | Meaning |
|------|---------|---------|
| `--ticker T [T ...]` | none (synthetic) | real symbols; 6-digit codes go to `pykrx`, everything else to `yfinance` |
| `--start YYYY-MM-DD` | `2018-01-01` | history start for real tickers (end = today) |
| `--days N` | `756` | synthetic trading days (~3 years) |
| `--tickers N` | `12` | synthetic universe size |
| `--horizon N` | `1` | label horizon in trading days; also the minimum embargo |
| `--folds N` | `4` | walk-forward folds |
| `--min-train N` | `0` → `max(60, 20·horizon)` | first training window length in trading days |
| `--cost-bps X` | `5.0` | one-way cost in bps applied to turnover |
| `--top-k N` | `0` (all names) | keep only the N strongest names per side |
| `--seed N` | `7` | synthetic generator seed (also seeds `numpy`) |
| `--offline` | on | force dependency-free fallbacks |
| `--pretrained` | off | let modules try their real backbone (see above) |
| `--out-dir PATH` | `./reports` | where the CSV/JSON report is written |
| `--quiet` | off | print only the comparison table |

### 6. What gets written

`reports/benchmark_<UTC>.csv` — one row per model, the same columns as the
printed table. `reports/benchmark_<UTC>.json` — the full record:

```json
{
  "generated_at_utc": "...",
  "data": "real (8 tickers, 2018-01-02 .. 2026-11-27)",
  "config": { "horizon": 5, "folds": 4, "cost_bps": 10.0, "...": "..." },
  "models": [
    { "model": "Kronos (AAAI 2026)", "backend": "kronos-pretrained",
      "IC": 0.0, "RankIC": 0.0, "Sharpe": 0.0,
      "folds": [ { "fold": 0, "train": "...", "test": "...",
                   "embargo_trading_days": 5, "n_predictions": 0 } ],
      "metrics": { "mean_ic": 0.0, "ic_ir": 0.0, "cost_drag": 0.0, "...": 0.0 } }
  ]
}
```

The JSON keeps the whole config and per-fold boundaries, which is what makes a
number checkable later: the embargo in trading days, the number of predictions,
`cost_drag` (gross minus net total return) and `n_folds` are all in `metrics`.

`BacktestResult` in Python carries `gross_returns`, `net_returns`,
`equity_curve`, the per-date `ic`/`rank_ic` series, the `weights` matrix and a
`fold_table()` — enough to plot or to test the IC series for significance
without re-running anything.

### 7. Reproducing a number

1. Fix the seed (`--seed`), the date range (`--start`) and the universe
   (`--ticker`) — the universe is part of the experiment, not a detail.
2. Keep `config` from the JSON next to the result; it contains every flag.
3. Pin the environment. `timesfm`, `chronos-forecasting` and `neuralforecast`
   move fast, and a version bump can change a forecast; write the resolved
   versions (`pip freeze > requirements.lock.txt`) next to any published table.
4. Record the commit (`git rev-parse HEAD`). Fallback backends are deterministic
   given the data; pretrained ones are not, unless `sample_count` is averaged and
   dates are fixed.

---

## Experimental guidelines

The rules below are the ones this repository actually enforces or provides a hook
for. Follow them and a reviewer can recompute your table; skip them and the
number is decoration.

### 1. Decide the label first

Everything downstream depends on two numbers: `horizon` and the label formula.

* Label = `close[t+h] / close[t] − 1` (written by `make_features`), i.e. you
  decide at the close of `t` and the position is held for `h` sessions.
* `horizon` sets the **minimum embargo** (`run_walk_forward` raises if
  `splitter.embargo < horizon`), the number of labels lost at the end of the
  sample, and the autocorrelation of the daily series.
* Longer horizons raise IC and reduce turnover, but they overlap labels: two
  consecutive dates share `h−1` days of the same return, so the effective number
  of independent observations is `T/h`, not `T`. Do not compute a t-stat as if it
  were `T`.

### 2. Choose the split deliberately

```python
WalkForwardSplitter(n_splits=4, test_size=None, min_train_size=252, embargo=5, expanding=True)
```

* `min_train_size` — the first training window. The runner's default
  `max(60, 20·horizon)` is a *floor* that makes small synthetic panels work, not
  a research setting. For daily equities use **≥ 252 trading days**, and prefer
  two years.
* `test_size` — `None` divides the remaining dates into `n_splits` equal blocks.
  Pass an explicit integer when you need comparable blocks across models.
* `expanding=True` (default) keeps all history in every fold: more data, but old
  regimes are never forgotten. `expanding=False` gives a rolling window of
  `min_train_size` days — better under non-stationarity, worse when data is
  scarce. Note that `run_walk_forward`'s built-in default splitter is expanding;
  pass your own splitter for rolling.
* Folds never overlap (`assert_no_leakage` checks it) and the test blocks are
  contiguous, so the concatenated out-of-sample series is a real equity curve.

### 3. Universe and data hygiene

* **At least 3 names per date** for any IC (`ic_series` skips thinner
  cross-sections), and realistically 20–50 for a cross-sectional model to have a
  cross-section. MASTER's inter-stock attention wants 30+; with 12 names it has
  almost nothing to attend to.
* Choose the universe with information available at the start of each test fold.
  Selecting today's surviving large caps and backtesting 2018 is survivorship
  bias, and it flatters every model equally, so it is invisible in a comparison.
* Adjusted prices (`auto_adjust=True`) are retroactive: a split or dividend in
  2024 changes the 2018 series. That is acceptable for return *shapes* and
  unacceptable if your features use price levels.
* Missing data: `make_features` drops rows whose 20-day warm-up is incomplete and
  any row with a missing feature, so the first ~20 sessions per ticker are lost.
  Check `len(features)` against `len(panel)` before trusting a short sample.

### 4. Signals, weights and exposure

* Predictors return a **raw score**; `predict_signal` standardises it
  cross-sectionally (`how="zscore"`, clipped to ±3, or `how="rank"` → `[-1, 1]`).
  For a single-name panel it falls back to an **expanding** z-score so scaling
  never peeks forward.
* `signals_to_weights` demeans the cross-section (`long_short=True` ⇒
  dollar-neutral) and normalises **gross exposure to 1**, so returns are per unit
  of capital and comparable across models with different score scales.
* `method="zscore"` keeps magnitude (concentrates in the tails),
  `method="rank"` uses ranks (equal-weighted among ranks), `method="equal"` takes
  signs only. `top_k` restricts to the k strongest names per side and is the
  single most effective lever on turnover.
* `long_short=False` clips negative signals to zero: a long-only book, no borrow
  assumption, and a very different (usually lower-vol) return series. Say which
  one your table uses.

### 5. Costs, capacity, and the part they hide

* `cost_bps` charges `bps/10⁴ × turnover` per day, on **one-way turnover**
  `0.5·Σ|w_t − w_{t−1}|`. It is a single-parameter proxy for commissions, spread
  and slippage — not for market impact, borrow cost, or the fact that you cannot
  trade the close you measured.
* 5 bps is a liquid large-cap assumption; 10 bps is more realistic for a mixed
  book; small caps and high-turnover signals need 20 bps or more.
* The bill scales linearly in `τ × b`: one-way turnover `τ` per day at `b` bps
  costs `τ × 252 × b/10⁴` a year. At 30% turnover that is **3.8% at 5 bps and
  7.6% at 10 bps** — larger than most daily signals' gross alpha. `cost_drag` in
  the JSON reports what the charge actually took out of this run (gross total
  return minus net total return), which compounds and therefore exceeds that
  linear estimate.
* `top_k` and a longer `horizon` are the two legitimate ways to cut turnover.
  Cutting it by smoothing the score across dates is fine; cutting it by trading
  only when you feel confident, chosen on the test set, is not.

### 6. Statistics: how many numbers is one number

* IC is **per date** and then averaged. Its standard error comes from the IC
  series, not from the number of stocks: `SE ≈ std(IC_t)/√T`. With `T = 250` and
  a daily IC std of 0.10, `SE ≈ 0.006`, so a mean IC of 0.02 is ~3σ — and a
  single fold is not evidence.
* Daily IC is autocorrelated (overlapping labels, persistent positions). For a
  t-stat, use a Newey–West / HAC correction with lags ≥ `horizon`.
* ICIR here is `mean/std(IC)·√252` — an annualised information ratio of the
  signal, useful for comparing stability, meaningless without the IC itself.
* **Multiple testing.** Trying four models and reporting the best inflates the
  best one's apparent edge. Report every row you ran (the benchmark does), and
  treat the difference between RankIC 0.021 and 0.026 as noise unless it survives
  a different seed, universe and period.
* Sharpe on 672 daily observations (overlapping if `horizon > 1`) of a
  dollar-neutral book is a point estimate with a wide interval; report MDD and
  turnover next to it.

### 7. What a results table must state

For any number that leaves this repository: the **universe** (names and how they
were chosen), the **period** of the out-of-sample test, `horizon`, the number of
**folds** and OOS days, `cost_bps`, the weighting (`top_k`, `long_short`), the
**backend** (`kronos-pretrained` vs `ridge-kline`, …), and the commit. Without
the backend column a fallback is indistinguishable from the paper's model, which
is the one mistake this repository exists to prevent.

### 8. Fallback vs pretrained: how to read the difference

| Backend | What actually ran | What its number means |
|---|---|---|
| `ridge-kline`, `gated-ridge`, `ar1-fallback`, `ridge-policy` | a few-parameter linear proxy inside the adapter | the pipeline works; the model is not the paper's |
| `torch-master` | `master_torch.MASTER` trained per fold from scratch | the architecture, not the authors' CSI checkpoints |
| `kronos-pretrained`, `timesfm`, `chronos`, `patchtst` | the real backbone, zero-shot (PatchTST fitted) | comparable to published zero-shot results, on your universe |

Promotion rule: a fallback row is a placeholder until the same adapter with
`use_pretrained=True` and the same folds produces a number, and only then does
the row earn the model's name. The `backend` column is written by the adapter at
`fit` time, so it always describes what ran.

---

## The leakage contract

Look-ahead bias is the default failure mode of stock-prediction code, and it
usually enters through three doors (plus one this lab adds). Each has an
explicit guard here.

**1. Feature time travel.** Every feature at date `t` is computed from prices up
to and including `t` (`ret_1`, `ret_5`, `ret_20`, `vol_20`, `ma_gap_20`,
`close_pos_20`, candle geometry, volume z-scores, market breadth).
`tests/test_core.py::TestPanelAndLeakage::test_features_never_peek_forward`
mutates a single day's close and asserts that no earlier feature row changes.

**2. Label overlap across the split boundary.** A label at `t` already contains
the return of `t + horizon`. The splitter therefore separates train and test by an
embargo of at least `horizon` trading days, and
`WalkForwardSplitter.assert_no_leakage(folds, horizon=h)` raises if a fold
violates it. `run_walk_forward` raises `ValueError` when the splitter's embargo is
shorter than the predictor's horizon. Methods that only split by date —
`train_test_split`, random KFold, a plain 80/20 date cut — leak whenever
`horizon > 0`.

**3. Preprocessing fitted on the test set.** Normalisation statistics, feature
selection, and hyper-parameter choices must come from the training window only.
`RidgeFallback` fits its mean/std per fold; the torch MASTER path trains per
fold; `BaseStockPredictor._memory_warning(features)` is a ready-made hook that
warns when a predictor is asked to score rows it was trained on (call it from
your own `predict` — the shipped adapters do not need it because
`run_walk_forward` never does that).

**4. Cross-sectional look-ahead (the one this lab adds).** The cross-section is
itself information. `cs_mom_rank_5` and `cs_vol_rank_20` are ranked **within the
date**, so they are safe; but choosing *which tickers* to put in the panel using
full-sample outcomes is not — and today's index membership applied to 2018
history brings exactly the same bias in through the `mkt_*` columns, because
those are averages over whatever panel you pass in. `make_features` cannot see
the difference: the panel is the place where this leak enters, so pass the same
universe for train and test, chosen ex ante.

What this repository does **not** claim to fix: survivorship bias in the universe
(a delisted ticker never appears), point-in-time fundamentals (adjusted prices are
retroactive), and the fact that "which papers to try" is itself a multiple-testing
problem.

---

## Metric definitions

| Metric | Definition | Reading |
|--------|------------|---------|
| **IC** | mean over dates of `corr(score_t, r_{t→t+h})` across stocks (Pearson, ≥ 3 names per date) | 0.02–0.05/day is respectable; > 0.15 out of sample usually means leakage |
| **Rank IC** | same with Spearman (rank) correlation | robust to fat tails; the number most factor desks report |
| **ICIR** | `mean(IC) / std(IC) × √252` | stability of the signal, not its size |
| **IC hit rate** | share of dates with `IC > 0` | consistency, independent of magnitude |
| **Sharpe** | `mean(net return) / std(net return) × √252` | after costs, dollar-neutral, gross exposure = 1 |
| **MDD** | `min(equity / running_max - 1)` | reported as a negative number |
| **Hit rate** | share of rows where `sign(score) == sign(realised)` | direction, ignoring magnitude |
| **Turnover** | `0.5 · Σ abs(w_t − w_{t−1})` per date | one-way; costs = `turnover × bps` |
| **Cost-adjusted return** | gross return − `bps/10⁴ × turnover` | a single-parameter cost model, not market impact |

Positions are formed from the close of `t` and held for the next `horizon`
sessions, so the daily series is indexed by the signal date and its return is the
forward return stored in the label. Weights are demeaned (dollar-neutral) and
normalised to unit gross exposure by default; `long_short=False` gives a long-only
book, `top_k` restricts to the k strongest names per side.

---

## Adding a new SOTA module

The registry discovers directories whose names start with two digits and that
contain a `predictor.py`, in name order. Nothing else is registered.

**1. Create the module.**

```bash
mkdir 05_yourmodel
```

**2. Implement `05_yourmodel/predictor.py`.**

```python
"""05 · YourModel — one paragraph on the paper and what is adapted."""

from __future__ import annotations

import pandas as pd

from core.base import BaseStockPredictor, RidgeFallback


class YourPredictor(BaseStockPredictor):
    name = "YourModel (NeurIPS 2026)"     # shown in the results table
    backend = "ridge-proxy"               # rewritten in fit() if the real model runs
    notes = "what ran, and what the fallback is"

    def __init__(self, horizon: int = 1, use_pretrained: bool = False,
                 kline: pd.DataFrame | None = None, alpha: float = 1.0, **kwargs):
        super().__init__(horizon=horizon)
        self.use_pretrained = use_pretrained
        self.kline = kline                # raw bars, if the model needs them
        self.alpha = alpha
        self._ridge: RidgeFallback | None = None

    @classmethod
    def is_available(cls) -> bool:        # True only if the optional deps import
        try:
            import torch  # noqa: F401
        except Exception:
            return False
        return True

    def attach_kline(self, panel: pd.DataFrame) -> "YourPredictor":
        self.kline = panel
        return self

    # your lazy import + per-date scoring loop live down here; keep them out of
    # __init__ and out of predict's fast path
    # def _load_backbone(self): ...
    # def _predict_with_backbone(self, features): ...

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "YourPredictor":
        if self.use_pretrained and self.is_available() and self.kline is not None:
            self._load_backbone()         # lazy import, download weights
            self.backend = "yourmodel-pretrained"
        else:
            columns = ["ret_1", "ret_5", "vol_20", "ma_gap_20"]
            self._columns = [c for c in columns if c in features.columns]
            self._ridge = RidgeFallback(alpha=self.alpha).fit(
                features[self._columns], target
            )
            self.backend = "ridge-proxy"
        self._train_index = features.index
        self._fitted = True
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        self._memory_warning(features)     # warns on in-sample scoring
        if self.backend == "yourmodel-pretrained":
            return self._predict_with_backbone(features)
        return self._ridge.predict(features[self._columns]).rename("score")


PREDICTOR = YourPredictor                   # how the registry finds the class
```

Conventions that matter:

* **`predict` returns raw scores, one per `(date, ticker)` row**, higher = more
  bullish, indexed exactly like the input. Do not standardise here —
  `predict_signal` does it, and double standardisation is a silent bug.
* **Never import the backbone at module level.** `core.registry` imports every
  `predictor.py` during discovery; a top-level `import torch` breaks the offline
  path for everyone.
* **Set `backend` in `fit`**, describing what actually ran. That column is the
  difference between a result and a claim.
* **Lazy weight download**, with an error message naming the extra to install
  (`pip install -e '.[yourmodel]'`). Add that extra to `pyproject.toml`.
* If the model needs raw bars, take `kline=<OHLCV panel>` in `__init__`, provide
  `attach_kline`, and slice history **up to and including** the scored date only.
  Convert the forecast into `E[close(t+h)]/close(t) − 1` so it is comparable to
  every other row.

**3. Document it in `05_yourmodel/README.md`** with the same shape as the existing
modules ([example](02_master/README.md)): paper title, venue, authors, official
repo, weights, license, the architecture in one diagram, how to install and run
the real backbone, what the fallback is, and the practical notes you hit while
porting.

**4. Add tests.** The repository's correctness argument is `tests/test_core.py`;
a new module is only as trustworthy as the invariants it passes. The checklist
the four existing modules pass:

| Test to add | What it pins down |
|-------------|-------------------|
| discovery | `[p.name for p in discover_modules()]` contains `05_yourmodel` |
| interface | the instance `isinstance(predictor, BaseStockPredictor)`, has a `name` and a `backend` |
| alignment | `predict_signal` returns exactly `len(test_rows)` values, indexed inside the panel, with no NaN |
| causality | changing one day's close does not change any earlier score (mirror `test_features_never_peek_forward`) |
| determinism | two `fit`s on the same rows give identical scores (with `random_state` fixed) |
| end to end | `run_walk_forward` finishes on 2 folds with finite `sharpe` and `mdd ≤ 0` |
| fallback honesty | `backend` is the fallback string when the optional dependency is absent |

```bash
python3 -m unittest discover -s tests -v
python3 examples/run_benchmark.py --quiet     # the new module must appear here
```

---

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `ValueError: not enough dates for 4 folds: have N, need at least M` | fewer dates than `min_train_size + embargo + 1`. Extend `--start`, raise `--days`, or lower `--min-train`/`--folds`. |
| `ValueError: no usable rows after feature warm-up` | less than ~20 sessions per ticker (features need a 20-day window) plus `horizon` days for the label. Load more history. |
| `RuntimeError: no fold produced any out-of-sample prediction` | the test blocks fall outside the dates that survived feature warm-up; usually a `--start`/`--days` mismatch. |
| `ImportError: yfinance is not installed` / `pykrx is not installed` | `pip install -e '.[data]'` |
| `ImportError: MASTERPredictor(use_torch_model=True) needs PyTorch` | you passed `--pretrained` without `torch`: `pip install -e '.[master]'`, or drop the flag. |
| `RuntimeWarning: KronosPredictor(use_pretrained=True) needs kline=<OHLCV panel>` | the CLI cannot attach raw bars; call `load_predictor(..., kline=panel)` from Python. |
| `NotFittedError: … predict called before fit()` | `run_walk_forward` calls `fit`; hand-written loops must too (`requires_training=True`). |
| `IC` / `RankIC` print `n/a` | fewer than 3 names per date, so no cross-section exists (`ic_series(min_names=3)`), or a dollar-neutral book on 2 names collapses to zero weights. |
| `ValueError: splitter embargo (0) must be >= label horizon (3)` | the embargo is the label's protection; raise it to `horizon`. |
| Kronos import fails with `The official Kronos package was not found` | the upstream repo is not on `PYTHONPATH` (see [Installation](#installation)). |
| Numbers differ from the table above | different `pandas`/`numpy`, or a different `--seed`/`--days`/`--tickers`. Pin versions and use the defaults to reproduce exactly. |

---

## Research caveats

* **Non-stationarity.** Factor premia decay; a model validated on 2015–2019 is
  usually wrong in 2022. Walk-forward evaluation is the minimum bar, not a
  guarantee — regimes absent from the training window are absent from the test
  window too.
* **Look-ahead bias.** See the leakage contract above. Adjusted prices
  (`auto_adjust=True`), as-of fundamentals and index-membership changes are all
  places where "today's knowledge" silently enters a historical backtest.
* **Transaction costs and capacity.** 5–10 bps per unit of turnover approximates a
  liquid large-cap book. Because `cost = turnover × bps` compounds through `252`
  trading days, a daily-refresh signal with 40%+ turnover pays **5% a year at
  5 bps and 10% at 10 bps** before slippage: a signal can be real and still
  unprofitable. Compute it (`cost_drag`) rather than eyeballing it.
* **Survivorship and shorting.** The synthetic universe has no delistings, and a
  dollar-neutral book assumes borrow is available at a modelled cost of zero.
* **Statistical significance.** Daily IC series are autocorrelated; a t-stat needs
  Newey–West correction, and testing many models on one dataset inflates the best
  one's apparent edge.
* **Fallbacks are baselines.** `ridge-kline`, `gated-ridge`, `ar1-fallback`,
  `ridge-policy` are dependency-free stand-ins built to prove the pipeline; they
  are not the papers' reported results and must not be quoted as such.
* **Pretrained ≠ published.** Even with real weights, the numbers here come from
  a different universe, period and cost model than any paper's table. Kronos and
  the TSFMs are zero-shot on daily bars; MASTER here is trained from scratch on
  tabular features, not on the authors' CSI300 Qlib dump.

---

## References & sources

### Papers and official implementations

Every model in this repository, with the exact artefact each adapter talks to.

| # | Model | Paper (title) | Authors | Venue / year | arXiv | DOI / proceedings | Official code | Weights | License |
|---|-------|---------------|---------|--------------|-------|-------------------|---------------|---------|---------|
| 01 | Kronos | *Kronos: A Foundation Model for the Language of Financial Markets* | Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang, Jian Li (Tsinghua University) | AAAI 2026 (accepted 2025-11-10) | [2508.02739](https://arxiv.org/abs/2508.02739) | — (proceedings not yet indexed at time of writing) | [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) | [NeoQuasar/Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini), [-small](https://huggingface.co/NeoQuasar/Kronos-small), [-base](https://huggingface.co/NeoQuasar/Kronos-base), tokenizers [-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k) / [-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | MIT (code + weights) |
| 02 | MASTER | *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting* | Tong Li, Zhaoyang Liu, Yanyan Shen, Xue Wang, Haokun Chen, Sen Huang (SJTU, Alibaba Group) | AAAI 2024, 38(1):162–170 | [2312.15235](https://arxiv.org/abs/2312.15235) | [10.1609/aaai.v38i1.27767](https://doi.org/10.1609/aaai.v38i1.27767) | [SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER) | `model/csi300_original_0.pkl`, `csi800_original_0.pkl`, `csi300_opensource_0.pkl`, `csi800_opensource_0.pkl` in the repo | MIT |
| 03a | TimesFM | *A Decoder-only Foundation Model for Time-series Forecasting* | Abhimanyu Das, Weihao Kong, Rajat Sen, Yichen Zhou (Google Research) | ICML 2024 | [2310.10688](https://arxiv.org/abs/2310.10688) | ICML 2024 (PMLR) | [google-research/timesfm](https://github.com/google-research/timesfm) | [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch), [google/timesfm-3.0-pytorch](https://huggingface.co/google/timesfm-3.0-pytorch) | code Apache-2.0; 2.5 weights Apache-2.0; **3.0 weights TimesFM Non-Commercial License v1.0** |
| 03b | Chronos | *Chronos: Learning the Language of Time Series* | Abdul Fatir Ansari et al. (AWS AI Labs) | TMLR 2024 | [2403.07815](https://arxiv.org/abs/2403.07815) | OpenReview [gerNCVqqtR](https://openreview.net/forum?id=gerNCVqqtR) | [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2), [amazon/chronos-bolt-small](https://huggingface.co/amazon/chronos-bolt-small) (+ tiny/mini/base) | Apache-2.0 |
| 03b′ | Chronos-2 | *Chronos-2* (technical report) | AWS AI Labs | 2025 | [2510.15821](https://arxiv.org/abs/2510.15821) | — | same repo | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) (120M) | Apache-2.0 |
| 03c | PatchTST | *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* | Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, Jayant Kalagnanam (Princeton, IBM Research) | ICLR 2023 | [2211.14730](https://arxiv.org/abs/2211.14730) | OpenReview [p-BhZSz59o4](https://openreview.net/forum?id=p-BhZSz59o4) | [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) (training script; this lab runs PatchTST through [Nixtla/neuralforecast](https://github.com/Nixtla/neuralforecast)) | trained from scratch; no official checkpoint | Apache-2.0 |
| 04a | FinGPT | *FinGPT: Open-Source Financial Large Language Models* | Hongyang Yang, Xiao-Yang Liu, Christina Dan Wang (AI4Finance Foundation, Columbia, NYU Shanghai) | IJCAI 2023, FinLLM symposium | [2306.06031](https://arxiv.org/abs/2306.06031) | — (symposium paper) | [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) | [huggingface.co/FinGPT](https://huggingface.co/FinGPT), e.g. `FinGPT/fingpt-sentiment_llama2-13b_lora` (LoRA adapter) | MIT (code); check each checkpoint card |
| 04b | FinRL | *FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance* | Xiao-Yang Liu, Hongyang Yang, Qian Chen, Runjia Zhang, Liuqing Yang, Bowen Xiao, Christina Dan Wang | ICAIF 2020 workshop | [2011.09607](https://arxiv.org/abs/2011.09607) | — (workshop paper, SSRN) | [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) | — (library; models trained locally) | MIT |

Related FinGPT papers used for the text channel's design, kept for completeness:
*FinGPT: Instruction Tuning Benchmark for Open-Source Large Language Models in
Financial Sentiment Analysis* ([arXiv:2310.04793](https://arxiv.org/abs/2310.04793),
NeurIPS 2023 workshop) and *Enhancing Financial Sentiment Analysis via Retrieval
Augmented Large Language Models* ([arXiv:2310.04027](https://arxiv.org/abs/2310.04027), ICAIF-23).

### Software and data dependencies

| Package / project | Used for | License | Notes |
|-------------------|----------|---------|-------|
| [numpy](https://numpy.org) / [pandas](https://pandas.pydata.org) | the whole `core/` | BSD-3-Clause / BSD-3-Clause | the only mandatory dependencies |
| [yfinance](https://github.com/ranaroussi/yfinance) | US/global OHLCV | Apache-2.0 | unofficial Yahoo Finance client; `auto_adjust=True` |
| [pykrx](https://github.com/sharebook-kr/pykrx) | KRX OHLCV by 6-digit code | MIT (per PyPI metadata) | scrapes KRX; needs network, respects no SLA |
| [Qlib](https://github.com/microsoft/qlib) | the *upstream* MASTER data stack (Alpha158, `CSZscoreNorm`, `RobustZScoreNorm`, CSI300/800 dumps) | MIT | not a dependency of this repo; needed only to use the authors' checkpoints |
| [NeuralForecast](https://github.com/Nixtla/neuralforecast) | maintained PatchTST implementation | Apache-2.0 | ≥ 3.3.1 requires Python ≥ 3.11 |
| [chronos-forecasting](https://pypi.org/project/chronos-forecasting/) | Chronos / Chronos-2 pipelines | Apache-2.0 | `Chronos2Pipeline.predict_df` |
| [timesfm](https://pypi.org/project/timesfm/) | TimesFM 2.5 checkpoint API | Apache-2.0 code; weights per model card | `TimesFM_2p5_200M_torch` |
| [PyTorch](https://pytorch.org) | every neural backbone | BSD-3-Clause | CPU is sufficient for Kronos-mini/small and the MASTER port |
| [Hugging Face Hub](https://huggingface.co) / `transformers` / `peft` | weight download, FinGPT LoRA | Apache-2.0 | `HF_HOME` controls the cache |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) / [gymnasium](https://github.com/Farama-Foundation/Gymnasium) | the RL half of module 04 | MIT | FinRL's agent layer |

Not a dependency, but the reference implementation for anything that needs a
production-grade Chinese-market factor pipeline: [Qlib](https://github.com/microsoft/qlib)
handlers produce the same 222-column layout (158 features + 63 market + label)
that MASTER's released checkpoints expect.

### BibTeX

```bibtex
@inproceedings{shi2026kronos,
  title     = {Kronos: A Foundation Model for the Language of Financial Markets},
  author    = {Shi, Yu and Fu, Zongliang and Chen, Shuo and Zhao, Bohan and
               Xu, Wei and Zhang, Changshui and Li, Jian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2026},
  note      = {arXiv:2508.02739}
}

@inproceedings{li2024master,
  title     = {MASTER: Market-Guided Stock Transformer for Stock Price Forecasting},
  author    = {Li, Tong and Liu, Zhaoyang and Shen, Yanyan and Wang, Xue and
               Chen, Haokun and Huang, Sen},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {38},
  number    = {1},
  pages     = {162--170},
  year      = {2024},
  doi       = {10.1609/aaai.v38i1.27767}
}

@inproceedings{das2024timesfm,
  title     = {A Decoder-only Foundation Model for Time-series Forecasting},
  author    = {Das, Abhimanyu and Kong, Weihao and Sen, Rajat and Zhou, Yichen},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2024},
  note      = {arXiv:2310.10688}
}

@article{ansari2024chronos,
  title   = {Chronos: Learning the Language of Time Series},
  author  = {Ansari, Abdul Fatir and Stella, Lorenzo and Turkmen, Caner and
             Zhang, Xiyuan and Mercado, Pedro and Shen, Huibin and Shchur, Oleksandr
             and Rangapuram, Syama Sundar and Pineda Arango, Sebastian and Kapoor, Shubham
             and Zschiegner, Jasper and Maddix, Danielle C. and Wang, Hao and
             Mahoney, Michael W. and Torkkola, Kari and Wilson, Andrew Gordon and
             Bohlke-Schneider, Michael and Wang, Yuyang},
  journal = {Transactions on Machine Learning Research (TMLR)},
  year    = {2024},
  note    = {arXiv:2403.07815}
}

@inproceedings{nie2023patchtst,
  title     = {A Time Series is Worth 64 Words: Long-term Forecasting with Transformers},
  author    = {Nie, Yuqi and Nguyen, Nam H. and Sinthong, Phanwadee and Kalagnanam, Jayant},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  note      = {arXiv:2211.14730}
}

@inproceedings{yang2023fingpt,
  title     = {FinGPT: Open-Source Financial Large Language Models},
  author    = {Yang, Hongyang and Liu, Xiao-Yang and Wang, Christina Dan},
  booktitle = {FinLLM Symposium at IJCAI},
  year      = {2023},
  note      = {arXiv:2306.06031}
}

@article{liu2020finrl,
  title   = {FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance},
  author  = {Liu, Xiao-Yang and Yang, Hongyang and Chen, Qian and Zhang, Runjia and
             Yang, Liuqing and Xiao, Bowen and Wang, Christina Dan},
  journal = {SSRN / ICAIF-2020 Deep RL in Finance Workshop},
  year    = {2020},
  note    = {arXiv:2011.09607}
}
```

Citing this repository itself:

```bibtex
@misc{fin-ai-sota-lab,
  title        = {fin-ai-sota-lab: a leakage-safe research harness for financial AI},
  author       = {WOOJYE},
  year         = {2026},
  howpublished = {\url{https://github.com/leewoojye/fin-ai-sota-lab}}
}
```

### How the citations were checked

Titles, author lists and venues above were read from the arXiv abstract pages and
the AAAI/OpenReview records; repository licenses come from the GitHub API; model
IDs and their license tags from the Hugging Face API. Where a fact could not be
confirmed (for example a DOI for the AAAI-26 Kronos paper, which had not been
indexed at the time of writing) the cell says so rather than guessing. If you
find a drifted link, the fix belongs in this table — the per-module READMEs carry
the same references and should be corrected with it.

---

## License and disclaimer

MIT for this repository's own code ([`LICENSE`](LICENSE), © 2026 WOOJYE). That
file ends with a third-party notices appendix, so GitHub's licence detector
labels the repository *Other* — the code is MIT, and the appendix only restates
the upstream terms below. Each model module keeps its upstream license, and the
weights keep theirs — the two are not always the same:

| Upstream | Code | Weights | Practical note |
|----------|------|---------|----------------|
| Kronos | MIT | MIT | the most permissive of the four axes |
| MASTER | MIT | MIT (released `.pkl` checkpoints) | built on Qlib's data format |
| TimesFM | Apache-2.0 | 2.5: Apache-2.0 · **3.0: TimesFM Non-Commercial License v1.0** | commercial use of 3.0 runs through BigQuery / Google Cloud terms |
| Chronos / Chronos-Bolt / Chronos-2 | Apache-2.0 | Apache-2.0 | |
| PatchTST | Apache-2.0 | — (trained from scratch) | |
| FinGPT | MIT | per checkpoint card (many are LoRA on Llama-2, whose own license applies) | check the base model before redistributing |
| FinRL | MIT | — (trained locally) | |
| yfinance / pykrx | Apache-2.0 / MIT | — | both are unofficial data sources; respect their terms |

Check the upstream repositories before redistributing weights or data.

**Not investment advice.** Nothing here is a trading system, a recommendation, or
a guarantee of performance.
