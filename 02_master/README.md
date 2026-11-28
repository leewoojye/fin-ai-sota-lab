# 02 · MASTER — Market-Guided Stock Transformer

| | |
|---|---|
| **Paper** | *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting* |
| **Venue** | AAAI 2024 · [AAAI proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/27767) · [arXiv:2312.15235](https://arxiv.org/abs/2312.15235) |
| **Official code** | [SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER) · MIT (the URL `SJTU-Quant/MASTER` redirects here) |
| **Checkpoints** | `model/csi300_original_0.pkl`, `csi800_original_0.pkl`, `csi300_opensource_0.pkl`, `csi800_opensource_0.pkl` |
| **Our adapter** | `predictor.py` → `MASTERPredictor(BaseStockPredictor)` + `master_torch.py` (encoder) |

## The idea in one paragraph

Returns are cross-sectional: on any given day what matters is not whether a stock
goes up, but whether it beats its peers. MASTER makes that the shape of the
model. On each date it takes an `N × T × F` tensor — `N` stocks, `T = 8` days of
history, `F = 222` features — and (1) **gates** the 158 stock factors with a
vector `m` of market information, so a factor is switched on or off depending on
the regime; (2) runs **intra-stock** temporal attention over the 8 days of each
stock; (3) runs **inter-stock** attention across the `N` stocks of that date, so
momentary co-movement is modelled explicitly; (4) aggregates the window with the
last hidden state as query and decodes one score per stock.

## Architecture

```
N stocks × T=8 days × F=222
        │
        ├── market information m (63 cols, shared by all stocks, from x[:, -1, 158:221])
        │        └──▶ Gate: softmax(W·m / β) · d_feat   → per-feature weights
        ▼
  x[:, :, :158] ⊙ gate          (feature gating: regime-dependent factor selection)
        │
  Linear(158 → d_model) + PositionalEncoding
        │
  TAttention   intra-stock attention over T=8 days, per stock
        │
  SAttention   inter-stock attention over N stocks, per day  (O(N²))
        │
  TemporalAttention   query = last hidden state → weighted sum over T
        │
  Linear(d_model → 1)  → one score per stock
```

Official hyper-parameters (`main.py`): `d_feat=158, d_model=256, t_nhead=4,
s_nhead=2, dropout=0.5, gate_input_start_index=158, gate_input_end_index=221,
β=5` for CSI300 (`β=2` for CSI800), `lr=1e-5`, `n_epoch=1`, early stopping at a
training-loss threshold of 0.95.

## Data layout matters

The released code consumes a Qlib dump with an unusual but important shape:

* `N` ≈ 300 (CSI300) or 800 (CSI800) stocks per prediction date.
* `T = 8` look-back days.
* `F = 222` = **158 Alpha158 factors + 63 market-information columns + 1 label**.

The 63 market columns are built from CSI300/CSI500/CSI800 indices: the index
return, rolling means/stds of returns over 5/10/20/30/60 days, and rolling
means/stds of traded amount over the same windows. They are identical across
stocks on a date — which is precisely why they can act as a gate.

Preprocessing, as described in the repo:

1. Features: `RobustZScoreNorm` (median/MAD estimated on the **training span**,
   then applied to validation/test — no leakage), clip to ±3, `Fillna(0)`.
2. Labels: drop NaN, drop the most extreme 5% during training (`DropExtremeLabel`),
   then `CSZscoreNorm` (cross-sectional z-score per date).
3. Metrics: IC/RankIC are unaffected by whether labels were normalised; NaN
   labels are ignored.

Note the maintainers' 2025-06-26 notice: the linked Qlib implementation had a
validation-processor bug, and the published validation/test dumps contain ~95%
of stocks per day. It affects neither the checkpoints nor the reported results,
and an open-data alternative (`chenditc/investment_data` releases) is provided.

## Run the real encoder

```bash
pip install -e '.[master]'      # torch only; data pipeline is yours
```

```python
from core.data_loader import load_ohlcv, to_panel, make_features
from core.registry import load_predictor

panel = to_panel({t: load_ohlcv(t, "2019-01-01") for t in tickers})   # ≥ 30 names for SAttention
X, y = make_features(panel, horizon=5, include_market=True)

master = load_predictor("02_master", use_torch_model=True, lookback=8, epochs=3, d_model=64)
signal = master.fit(X.loc[:"2023-12-31"], y.loc[:"2024-06-30"]).predict_signal(X.loc["2024-07-01":])
```

`master_torch.py` re-implements the encoder faithfully (Gate / TAttention /
SAttention / TemporalAttention) and adds: `build_windows()` to turn the lab's
long `(date, ticker)` panel into per-date `(N, T, F)` batches, `train_master()`
(MSE on CS-z-scored labels with the extreme 2.5% dropped on each side, Adam), and
`score_batches()`. Market columns are appended **last** so their index range can
be handed to the gate exactly as in the official code.

Two honest limitations of this port: it trains from scratch per fold rather than
loading the authors' CSI checkpoints (their feature space is not the lab's), and
`d_model=64` is a CPU-friendly default — the paper uses 256.

## The offline fallback

`backend="gated-ridge"`. A ridge regression on factor features whose
cross-sectional z-scores are multiplied by `1 + 0.5·tanh(m̄)`, where `m̄` is the
mean of the standardized market-information columns for that date. That is a
one-parameter caricature of the paper's gate — enough to show the gating path is
wired, not enough to claim MASTER's performance.

## Practical notes

* **Sample size.** A date with 12 names gives SAttention almost nothing to
  attend to; use 30+ names, ideally a few hundred.
* **β.** The gate temperature is universe dependent (5 for CSI300, 2 for CSI800
  in the paper). If gating saturates (one factor dominating), raise β.
* **Label normalisation.** `CSZscoreNorm` is what makes the MSE loss meaningful
  across dates; skipping it lets high-volatility days dominate.
* **Liquidity.** CSI300/800 filtering is part of the original protocol; on a
  retail universe expect a weaker effect for reasons that have nothing to do with
  the architecture.

## Reference

```bibtex
@inproceedings{li2024master,
  title     = {Master: Market-guided stock transformer for stock price forecasting},
  author    = {Li, Tong and Liu, Zhaoyang and Shen, Yanyan and Wang, Xue and
               Chen, Haokun and Huang, Sen},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2024}
}
```
