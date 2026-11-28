# 01 · Kronos — a foundation model for the language of financial K-lines

| | |
|---|---|
| **Paper** | *Kronos: A Foundation Model for the Language of Financial Markets* |
| **Venue** | AAAI 2026 (accepted 2025-11-10) · [arXiv:2508.02739](https://arxiv.org/abs/2508.02739) |
| **Official code** | [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) · MIT |
| **Weights** | `NeoQuasar/Kronos-mini`, `NeoQuasar/Kronos-small`, `NeoQuasar/Kronos-base` (+ tokenizers) on Hugging Face |
| **Our adapter** | `predictor.py` → `KronosPredictor(BaseStockPredictor)` |

## Why this model

Generic time-series foundation models (TimesFM, Chronos) are trained on
sensors, traffic, electricity and retail demand. K-lines look nothing like
that: heavy tails, near-zero autocorrelation in returns, volatility clustering,
and a very high noise-to-signal ratio. Kronos is trained *only* on
candlesticks — over 12 billion K-line records from 45 global exchanges, at
minute bars and daily bars — so the tokenizer's vocabulary already encodes the
shapes a trader would name.

## Architecture

```
OHLCV bars ──▶ hierarchical tokenizer ──▶ discrete tokens ──▶ decoder-only Transformer
                 │                                               │
                 │  BSQuantizer: coarse "pre" token (s1 bits)    │ autoregressive
                 │  + fine  "post" token (s2 bits)               │ next-token prediction
                 ▼                                               ▼
          continuous ── reconstruction                     sampled future bars
```

1. **Tokenizer stage.** A transformer encoder/decoder with Binary Spherical
   Quantization compresses continuous multi-dimensional bars into *hierarchical*
   discrete tokens: a coarse token plus a fine residual token. Quantising in two
   levels keeps the codebook small while preserving intraday detail.
2. **Autoregressive stage.** A decoder-only Transformer is pre-trained on token
   streams, so every downstream task — forecasting, imputation of missing bars,
   conditional generation — is expressed as token prediction.

Forecasting is therefore **sampling**, not regression: `T` (temperature),
`top_p`/`top_k` and `sample_count` control the trajectory ensemble, and the
spread across samples is a usable uncertainty estimate.

## Model zoo

| Model | Tokenizer | Context | Params | Open |
|-------|-----------|---------|--------|------|
| Kronos-mini | `Kronos-Tokenizer-2k` | 2048 | 4.1M | ✅ |
| Kronos-small | `Kronos-Tokenizer-base` | 512 | 24.7M | ✅ |
| Kronos-base | `Kronos-Tokenizer-base` | 512 | 102.3M | ✅ |
| Kronos-large | `Kronos-Tokenizer-base` | 512 | 499.2M | ❌ |

`Kronos-small`/`base` cap the context at **512** bars, and their tokenizer at 2k;
pass a `lookback` at or below the cap.

## Install and run the real model

The official release is a repository, not a PyPI package:

```bash
git clone https://github.com/shiyu-coder/Kronos /opt/Kronos
pip install -r /opt/Kronos/requirements.txt
export PYTHONPATH=/opt/Kronos:$PYTHONPATH          # exposes the `model` package

pip install -e '.[kronos]'                          # torch, huggingface_hub, einops, safetensors
```

Official API (from the repo's README):

```python
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
predictor = KronosPredictor(model, tokenizer, max_context=512)

pred_df = predictor.predict(
    df=x_df,                 # DataFrame with open, high, low, close (+ volume, amount)
    x_timestamp=x_timestamp, # timestamps of the history
    y_timestamp=y_timestamp, # timestamps to forecast
    pred_len=120,
    T=1.0, top_p=0.9, sample_count=1,
)
# -> DataFrame(open, high, low, close, volume, amount) indexed by y_timestamp
```

Through this lab:

```python
from core.data_loader import load_ohlcv, to_panel, make_features
from core.registry import load_predictor

panel = to_panel({"AAPL": load_ohlcv("AAPL", "2022-01-01"),
                  "MSFT": load_ohlcv("MSFT", "2022-01-01"),
                  "NVDA": load_ohlcv("NVDA", "2022-01-01")})
X, y = make_features(panel, horizon=1)

kronos = load_predictor("01_kronos", use_pretrained=True, kline=panel, lookback=400)
signal = kronos.fit(X.loc[:"2023-12-31"], y.loc[:"2023-12-31"]).predict_signal(X.loc["2024-01-01":])
```

`attach_kline(panel)` is mandatory for the pretrained path: the base interface
carries tabular features, and Kronos needs raw bars as context. The adapter
then, for each test date and ticker, slices the panel **up to that date only**,
samples `horizon` future bars, and converts the mean sampled close into an
expected return `E[close(t+h)] / close(t) − 1` — which is exactly the
cross-sectional quantity the metrics compare against.

## The offline fallback

`backend="ridge-kline"`. A ridge regression on bar-shape features — candle body,
upper/lower shadows, range, volume z-score, volume ratio, 1/5-day returns,
20-day volatility, MA gap, position in the 20-day range. It is the cheapest
approximation of "what the tokenizer sees", it is deterministic, and it runs on
any machine. It is **not** Kronos and its IC must never be quoted as a Kronos
result.

## Practical notes

* **Cost.** One model call per date × ticker. With 500 test dates and 12 tickers
  that is 6,000 autoregressive samples; the adapter evaluates at most
  `max_inference_dates` (default 60) evenly spaced dates. Raise it when you can
  afford the compute, and consider `predict_batch` (same-length contexts) for a
  real speed-up.
* **Context length.** `lookback` is clamped to `max_context` (512 for
  small/base). Longer history does not help those checkpoints.
* **Input hygiene.** The official `predict` rejects NaN in price/volume columns
  and fills missing volume with zeros; feed it cleaned bars.
* **Fine-tuning.** The authors released fine-tuning scripts (2025-08-17) in
  `finetune/` and `finetune_csv/` if you want to adapt to a single exchange or
  bar interval.
* **Evaluation reality.** Sampling variance means IC estimates on 60 dates are
  noisy; average `sample_count` trajectories and report across several seeds.

## Reference

```bibtex
@inproceedings{shi2026kronos,
  title     = {Kronos: A Foundation Model for the Language of Financial Markets},
  author    = {Shi, Yu and Fu, Zongliang and Chen, Shuo and Zhao, Bohan and
               Xu, Wei and Zhang, Changshui and Li, Jian},
  booktitle = {AAAI},
  year      = {2026},
  note      = {arXiv:2508.02739}
}
```
