# 03 · Time-series foundation model baselines — TimesFM · Chronos · PatchTST

| | |
|---|---|
| **TimesFM** | *A decoder-only foundation model for time-series forecasting* — **ICML 2024** · [arXiv:2310.10688](https://arxiv.org/abs/2310.10688) · [google-research/timesfm](https://github.com/google-research/timesfm) (Apache-2.0) |
| **Chronos** | *Chronos: Learning the Language of Time Series* — **TMLR 2024** · [arXiv:2403.07815](https://arxiv.org/abs/2403.07815); *Chronos-2* [arXiv:2510.15821](https://arxiv.org/abs/2510.15821) · [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) (Apache-2.0) |
| **PatchTST** | *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* — **ICLR 2023** · [arXiv:2211.14730](https://arxiv.org/abs/2211.14730) · [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) (Apache-2.0) |
| **Our adapter** | `predictor.py` → `TSFMBaselinePredictor(BaseStockPredictor)` |

## Why generic forecasters belong in a finance repo

A financial-AI result means nothing without a strong, boring baseline. If a
bespoke stock model cannot beat a zero-shot time-series foundation model — after
costs, on the same folds, with the same embargo — the bespoke modelling is not
earning its complexity. These three are the best-maintained public options, and
they are cheap: one checkpoint, no fine-tuning, CPU-friendly at these sizes.

## What each one actually does

### TimesFM (Google Research, ICML 2024)

Decoder-only Transformer over **input and output patches**. The series is
chunked into patches, embedded, and decoded autoregressively into the next
patches, which keeps the token count short and the context long.

* Current line: **TimesFM 2.5** (`google/timesfm-2.5-200m-pytorch`, 200M) and
  **TimesFM 3.0** (Aug 2026, adds native multivariate targets and past/future
  covariates; `google/timesfm-3.0-pytorch`).
* API used here (2.5, `timesfm>=1.3`):

```python
from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

tfm = TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
tfm.compile(ForecastConfig(max_context=512, max_horizon=5))
point, quantiles = tfm.forecast(horizon=5, inputs=[values])   # point: (1, h)
```

* Versions 1.0/2.0 are archived in the repo's `v1/` (install `timesfm==1.3.0`).
* The open weights are not an officially supported Google product; commercial
  use of the 3.0 weights is clarified in the repo's license notice.

### Chronos (Amazon Science, TMLR 2024 → Chronos-2, 2025)

* **Chronos (original):** scale the series, tokenise values into a fixed
  vocabulary, and let a language-model head predict the next tokens; sample many
  trajectories to get a distribution.
* **Chronos-Bolt:** patch the context and emit quantiles **directly** in one
  pass — up to 250× faster and 20× more memory-efficient than same-size Chronos,
  with lower error (tiny 9M, mini 21M, small 48M, base 205M).
* **Chronos-2** (Oct 2025, 120M): zero-shot univariate, multivariate *and*
  covariate-informed forecasting; best pretrained model on fev-bench, GIFT-Eval
  and Chronos Benchmark II per the model card.

API used here (`amazon/chronos-2` through `predict_df`):

```python
from chronos import Chronos2Pipeline

pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
pred_df = pipe.predict_df(
    context_df,                      # id, timestamp, target
    prediction_length=5,
    quantile_levels=[0.5],
    id_column="id", timestamp_column="timestamp", target="target",
)
```

### PatchTST (ICLR 2023)

Two ideas, both now standard:

1. **Patching** — split the series into sub-series patches used as tokens, which
   shortens the sequence and enriches each token's semantics.
2. **Channel independence** — one univariate series per channel, sharing the
   embedding and Transformer weights across channels.

Reported in the paper: PatchTST/64 cuts MSE by 21.0% and MAE by 16.7% versus the
best Transformer baselines on long-horizon benchmarks (PatchTST/42: 20.2%/16.4%),
and the self-supervised variant beats supervised baselines when transferred.
The official repo is a training script (`run_longExp.py`), not a package — so the
adapter uses NeuralForecast's maintained `PatchTST`:

```python
from neuralforecast import NeuralForecast
from neuralforecast.models import PatchTST

nf = NeuralForecast(models=[PatchTST(h=5, input_size=336, max_steps=200)], freq="B")
nf.fit(long_df)          # unique_id, ds, y
forecast = nf.predict()
```

## How the lab uses them

All three forecast a *price path*; the lab scores a *cross-section of returns*.
For each date and ticker the adapter takes the close history up to that date
only, forecasts `horizon` steps, and returns
`E[close(t+h)] / close(t) − 1`. The cross-sectional standardization in
`BaseStockPredictor.predict_signal` then makes the score comparable across
tickers, which is the quantity IC measures.

```python
from core.registry import load_predictor

tsfm = load_predictor("03_tsfm_baselines", model="chronos", use_pretrained=True,
                      kline=panel, max_inference_dates=60)
tsfm.fit(train_features, train_target)
signal = tsfm.predict_signal(test_features)
```

`model` accepts `"timesfm"`, `"chronos"`, `"patchtst"`; `attach_kline(panel)` is
required for the pretrained paths (a forecaster needs raw closes, not features).

## The offline fallback

`backend="ar1-fallback"`. An AR(1) with drift, fitted per fold on `ret_1`
(`ret_{t+1} = a + b·ret_t`). It is the weakest possible time-series model, which
is exactly why it is useful: when a fallback AR(1) beats a fancier adapter on
synthetic data, the fancier adapter is not contributing anything yet.

## Practical notes

* **Univariate bias.** All three forecast one series at a time; nothing in them
  knows the market exists. Expect weak cross-sectional IC relative to models that
  see the cross-section (this is a fair comparison, not a strawman).
* **Price vs. return.** Feeding close prices means the model spends capacity on
  the level; feeding log-returns is usually better behaved for equities, at the
  cost of losing the level's mean reversion.
* **Cost.** One forecast per date × ticker. `max_inference_dates` (default 60)
  caps the evaluation; `PatchTST` fits once over all tickers and then predicts.
* **Chronos-2 context.** It supports covariates; adding volume or market returns
  as past-only covariates is the obvious next step and is left to the user.
* **Version drift.** These packages move fast (TimesFM 3.0, Chronos-2). Pin
  versions in a lock file before publishing numbers.

## References

```bibtex
@inproceedings{das2024timesfm,
  title     = {A decoder-only foundation model for time-series forecasting},
  author    = {Das, Abhimanyu and Kong, Weihao and Sen, Rajat and Zhou, Yichen},
  booktitle = {ICML},
  year      = {2024}
}
@article{ansari2024chronos,
  title   = {Chronos: Learning the Language of Time Series},
  author  = {Ansari, Abdul Fatir and others},
  journal = {Transactions on Machine Learning Research},
  year    = {2024}
}
@inproceedings{nie2023patchtst,
  title     = {A Time Series is Worth 64 Words: Long-term Forecasting with Transformers},
  author    = {Nie, Yuqi and Nguyen, Nam H. and Sinthong, Phanwadee and Kalagnanam, Jayant},
  booktitle = {ICLR},
  year      = {2023}
}
```
