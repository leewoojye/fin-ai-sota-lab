# fin-ai-sota-lab

**A leakage-safe research harness for financial AI, with runnable adapters for four SOTA axes.**

![python](https://img.shields.io/badge/python-3.9%2B-blue)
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

---

## The four SOTA axes

| # | Family | Paper & venue | Official code | Key idea | Strengths | Limits |
|---|--------|---------------|---------------|----------|-----------|--------|
| 01 | **Kronos** | *Kronos: A Foundation Model for the Language of Financial Markets* — **AAAI 2026** ([arXiv:2508.02739](https://arxiv.org/abs/2508.02739)) | [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) (MIT) | Two stages: a hierarchical discrete tokenizer turns OHLCV bars into tokens, then a decoder-only Transformer is pre-trained on those token streams (45+ exchanges); forecasting = autoregressive sampling with `T`, `top_p`, `sample_count` | Pretrained on K-lines rather than generic series; one backbone for forecasting, imputation, generation; small checkpoints (4.1M–102.3M) run on CPU | Generative sampling is stochastic and slow per date×ticker; needs a K-line context (raw OHLCV), not tabular factors; univariate, so cross-sectional ranking must be built outside the model |
| 02 | **MASTER** | *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting* — **AAAI 2024** ([paper](https://ojs.aaai.org/index.php/AAAI/article/view/27767), [arXiv:2312.15235](https://arxiv.org/abs/2312.15235)) | [SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER) (MIT) | Market state gates the 158 stock factors (`d·softmax(Wm/β)`), then intra-stock temporal attention → inter-stock cross-sectional attention → temporal aggregation → one score per stock | Natively cross-sectional (what IC actually measures); explicit regime conditioning; strong CSI300/CSI800 baselines with published checkpoints | Built around a fixed 222-column Qlib data layout (158 factors + 63 market + label); dates are strictly daily and CSI-specific; attention over N stocks per date costs O(N²) |
| 03 | **TSFM baselines** | *A decoder-only foundation model for time-series forecasting* — **ICML 2024** ([arXiv:2310.10688](https://arxiv.org/abs/2310.10688)); *Chronos: Learning the Language of Time Series* — **TMLR 2024** ([arXiv:2403.07815](https://arxiv.org/abs/2403.07815)); *A Time Series is Worth 64 Words* (PatchTST) — **ICLR 2023** ([arXiv:2211.14730](https://arxiv.org/abs/2211.14730)) | [google-research/timesfm](https://github.com/google-research/timesfm) (Apache-2.0), [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) (Apache-2.0), [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) (Apache-2.0) | Input/output patching + decoder-only Transformer (TimesFM); value tokenization into a LM vocabulary, or direct quantile heads over patches (Chronos / Chronos-Bolt); patching + channel independence (PatchTST) | Zero-shot, well maintained, strong quantile forecasts; the baseline any finance-specific claim has to beat; cheap to deploy | Trained on generic series — no cross-sectional structure, no factor knowledge, no cost model; univariate forecasts must be converted into relative scores; market non-stationarity is out of distribution |
| 04 | **Multimodal + RL** | *FinGPT: Open-Source Financial Large Language Models* — **IJCAI 2023 FinLLM** ([arXiv:2306.06031](https://arxiv.org/abs/2306.06031)); *FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading* — **ICAIF 2020 workshop** ([arXiv:2011.09607](https://arxiv.org/abs/2011.09607)) | [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) (MIT), [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) (MIT) | Text channel: instruction-tuned financial LLMs score news/filings. Policy channel: gym-style market env + PPO/A2C/SAC agents emit target weights | Brings information prices do not contain (news, filings) and an explicit position-sizing / cost-aware objective | Two heavy stacks to keep in sync; LLM latency and cost per decision; RL reward hacking, regime overfit and reproducibility issues; FinRL's production line has moved to FinRL-X / FinRL-Trading |

`02_master/master_torch.py` is a compact re-implementation of MASTER's encoder
(Gate, TAttention, SAttention, TemporalAttention) adapted from the authors' MIT
code; attribution is kept in the file header. Everything else in this repository
is written from scratch against the papers' descriptions and the public APIs
listed above.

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
├── 01_kronos/                # README.md + predictor.py   (K-line foundation model)
├── 02_master/                # README.md + predictor.py + master_torch.py
├── 03_tsfm_baselines/        # README.md + predictor.py   (TimesFM / Chronos / PatchTST)
├── 04_multimodal_rl/         # README.md + predictor.py   (FinGPT × FinRL)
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

## Quickstart

```bash
git clone https://github.com/leewoojye/fin-ai-sota-lab.git
cd fin-ai-sota-lab
pip install -e .                     # numpy + pandas is enough for everything below
```

Run the offline benchmark (deterministic synthetic market, no network, seconds):

```bash
python3 examples/run_benchmark.py
```

Run it on real data:

```bash
# US / global through yfinance
pip install -e '.[data]'
python3 examples/run_benchmark.py --ticker AAPL MSFT NVDA AMD GOOGL --start 2018-01-01

# Korean equities through pykrx (6-digit codes are routed automatically)
python3 examples/run_benchmark.py --ticker 005930 000660 035420 --start 2019-01-01

# 5-day horizon, only the 3 strongest names per side, 3 folds, 10 bps costs
python3 examples/run_benchmark.py --horizon 5 --top-k 3 --folds 3 --cost-bps 10
```

Test:

```bash
python3 -m unittest discover -s tests -v
python3 -m pytest tests -q           # if pytest is installed
```

Use the framework directly:

```python
from core.data_loader import load_ohlcv, to_panel, make_features
from core.metrics import WalkForwardSplitter
from core.backtest import run_walk_forward
from core.registry import load_predictor

panel = to_panel({t: load_ohlcv(t, "2019-01-01") for t in ["AAPL", "MSFT", "NVDA", "AMD"]})
X, y = make_features(panel, horizon=5)

model = load_predictor("02_master")            # or "01_kronos", "03_tsfm_baselines", ...
result = run_walk_forward(
    model, X, y,
    splitter=WalkForwardSplitter(n_splits=4, min_train_size=252, embargo=5),
    cost_bps=10,
)
print(result.as_text())
print(result.fold_table())
```

### Benchmark output (offline, synthetic, seed 7)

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
model. Rerun with `--pretrained` and the real weights for real numbers.

---

## The leakage contract

Look-ahead bias is the default failure mode of stock-prediction code, and it
usually enters through three doors. Each has an explicit guard here.

**1. Feature time travel.** Every feature at date `t` is computed from prices up
to and including `t` (`ret_1`, `ret_5`, `vol_20`, `ma_gap_20`, candle geometry,
volume z-scores, market breadth). `tests/test_core.py::test_features_never_peek_forward`
mutates a single day's close and asserts that no earlier feature row changes.

**2. Label overlap across the split boundary.** A label at `t` already contains
the return of `t + horizon`. The splitter therefore separates train and test by an
embargo of at least `horizon` trading days, and `assert_no_leakage` raises if a
fold violates it. Methods that only split by date — `train_test_split`, random
KFold, a plain 80/20 date cut — leak whenever `horizon > 0`.

**3. Preprocessing fitted on the test set.** Normalisation statistics, feature
selection, and hyper-parameter choices must come from the training window only.
`RidgeFallback` fits its mean/std per fold; the torch MASTER path trains per fold;
the `_memory_warning` hook shouts if a predictor is asked to score rows it was
trained on.

What this repository does **not** claim to fix: survivorship bias in the universe
(a delisted ticker never appears), point-in-time fundamentals (adjusted prices are
retroactive), and the fact that "which papers to try" is itself a multiple-testing
problem.

---

## Metric definitions

| Metric | Definition | Reading |
|--------|------------|---------|
| **IC** | mean over dates of `corr(score_t, r_{t→t+h})` across stocks | 0.02–0.05/day is respectable; > 0.15 out of sample usually means leakage |
| **Rank IC** | same with Spearman (rank) correlation | robust to fat tails; the number most factor desks report |
| **ICIR** | `mean(IC) / std(IC) × √252` | stability of the signal, not its size |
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

## Research caveats

* **Non-stationarity.** Factor premia decay; a model validated on 2015–2019 is
  usually wrong in 2022. Walk-forward evaluation is the minimum bar, not a
  guarantee — regimes absent from the training window are absent from the test
  window too.
* **Look-ahead bias.** See the leakage contract above. Adjusted prices
  (`auto_adjust=True`), as-of fundamentals and index-membership changes are all
  places where "today's knowledge" silently enters a historical backtest.
* **Transaction costs and capacity.** 5–10 bps per unit of turnover approximates a
  liquid large-cap book. Daily-refresh signals with 40%+ turnover are paying 2–4%
  a year before slippage; a signal can be real and still unprofitable.
* **Survivorship and shorting.** The synthetic universe has no delistings, and a
  dollar-neutral book assumes borrow is available at a modelled cost of zero.
* **Statistical significance.** Daily IC series are autocorrelated; a t-stat needs
  Newey–West correction, and testing many models on one dataset inflates the best
  one's apparent edge.
* **Fallbacks are baselines.** `ridge-kline`, `gated-ridge`, `ar1-fallback`,
  `ridge-policy` are dependency-free stand-ins built to prove the pipeline; they
  are not the papers' reported results and must not be quoted as such.

---

## Adding a paper

1. `mkdir 05_yourmodel` and write `predictor.py`:

```python
from core.base import BaseStockPredictor

class YourPredictor(BaseStockPredictor):
    name = "YourModel (NeurIPS 2026)"
    backend = "official"
    def fit(self, features, target):
        self._fitted = True
        return self
    def predict(self, features):
        return features["ret_5"].rename("score")     # higher = more bullish
```

2. `PREDICTOR = YourPredictor` at the bottom.
3. Add `05_yourmodel/README.md` with paper, venue, official repo, architecture,
   and how to swap the fallback for the real backbone.

`core.registry` picks it up automatically; `examples/run_benchmark.py` will
include it in the next run.

---

## References

* Shi et al. *Kronos: A Foundation Model for the Language of Financial Markets.* AAAI 2026. arXiv:2508.02739 · [code](https://github.com/shiyu-coder/Kronos)
* Li et al. *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting.* AAAI 2024. arXiv:2312.15235 · [code](https://github.com/SJTU-DMTai/MASTER)
* Das et al. *A decoder-only foundation model for time-series forecasting.* ICML 2024. arXiv:2310.10688 · [code](https://github.com/google-research/timesfm)
* Ansari et al. *Chronos: Learning the Language of Time Series.* TMLR 2024. arXiv:2403.07815 · [code](https://github.com/amazon-science/chronos-forecasting)
* Nie et al. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* ICLR 2023. arXiv:2211.14730 · [code](https://github.com/yuqinie98/PatchTST)
* Yang et al. *FinGPT: Open-Source Financial Large Language Models.* IJCAI 2023 FinLLM. arXiv:2306.06031 · [code](https://github.com/AI4Finance-Foundation/FinGPT)
* Liu et al. *FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance.* ICAIF 2020 workshop. arXiv:2011.09607 · [code](https://github.com/AI4Finance-Foundation/FinRL)

## License

MIT for this repository's own code. Each model module keeps its upstream
license — Kronos and MASTER are MIT, TimesFM / Chronos / PatchTST are
Apache-2.0, FinGPT and FinRL are MIT. Check the upstream repositories before
redistributing their weights.

**Not investment advice.** Nothing here is a trading system, a recommendation, or
a guarantee of performance.
