# 04 · Multimodal + reinforcement learning — FinGPT × FinRL

| | |
|---|---|
| **FinGPT** | *FinGPT: Open-Source Financial Large Language Models* — **IJCAI 2023 FinLLM** · [arXiv:2306.06031](https://arxiv.org/abs/2306.06031); instruction-tuning benchmark [arXiv:2310.04793](https://arxiv.org/abs/2310.04793) (NeurIPS 2023 workshop); RAG sentiment [arXiv:2310.04027](https://arxiv.org/abs/2310.04027) (ICAIF-23) · [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) (MIT) |
| **FinRL** | *FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance* — **ICAIF 2020 workshop** · [arXiv:2011.09607](https://arxiv.org/abs/2011.09607) · [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) (MIT) |
| **Our adapter** | `predictor.py` → `MultimodalRLPredictor(BaseStockPredictor)` |

## Why these two together

They solve different halves of the same problem, and each is incomplete alone.

* **FinGPT** produces *beliefs*: instruction-tuned financial LLMs that turn a
  headline, filing or earnings call into a polarity score, and the
  **FinGPT-Forecaster** demo that answers "given this price series and recent
  news, where does it go next, and by how much?" It has no position sizing, no
  cost model, no risk budget.
* **FinRL** produces *positions*: gym-style market environments
  (`StockTradingEnv`) plus DRL agents (PPO, A2C, SAC, DDPG through
  Stable-Baselines3, ElegantRL or RLlib) that output target weights each step. It
  optimises realised P&L and knows nothing about *why* a name should move.

Sentiment as an observation feature + a policy as the position sizer is the
arrangement this module makes explicit:

```
headlines / filings ──▶ FinGPT sentiment ──┐
                                            ├──▶ combined score ──▶ weights ──▶ core.backtest
price · volume · regime features ──────────┘        (FinRL-style policy)
```

## FinGPT in practice

The project ships several generations; what matters for this lab is the sentiment
head. Checkpoints live under the [FinGPT Hugging Face org](https://huggingface.co/FinGPT),
e.g. `FinGPT/fingpt-sentiment_llama2-13b_lora` (a **LoRA adapter**, so `peft` and
a matching Llama-2 base are needed) and smaller distilled sentiment models.
FinGPT-Forecaster (released Nov 2023) wraps a price+news prompt into a
direction/magnitude answer with a hosted demo.

```bash
pip install -e '.[fingpt]'        # torch, transformers, peft, accelerate
```

```python
from core.registry import load_predictor

model = load_predictor("04_multimodal_rl", use_fingpt=True, sentiment_weight=0.4)
model.fit(train_features, train_target)
signal = model.predict_signal(test_features)
```

The loader used in this repo:

```python
from 04_multimodal_rl.predictor import FinGPTScorer   # loaded by path in practice
scorer = FinGPTScorer(model_id="FinGPT/fingpt-sentiment_llama2-13b_lora")
polarity = scorer.score_texts(["Q3 revenue beat consensus by 8%",
                               "Regulator opens probe into accounting"])   # -> [-1, 1]
```

Because the numbered folder is not an importable package, in code you load it via
`core.registry`:

```python
from core.registry import load_predictor_module
mod = load_predictor_module("04_multimodal_rl")
scorer = mod.FinGPTScorer()
```

## FinRL in practice

```bash
pip install -e '.[finrl]'        # finrl, stable-baselines3, gymnasium
```

```python
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.agents.stablebaselines3.models import DRLAgent

env = StockTradingEnv(df=price_df, stock_dim=N, hmax=100, initial_amount=1_000_000,
                      buy_cost_pct=1e-3, sell_cost_pct=1e-3, ...)
agent = DRLAgent(env=env)
trained = agent.train(agent.get_model("ppo"), total_timesteps=100_000)
actions = DRLAgent.DRL_prediction(model=trained, environment=env)   # date × ticker weights
```

Then score those actions on the *same* walk-forward folds as every other model:

```python
from core.registry import load_predictor_module
signal_from_weights = load_predictor_module("04_multimodal_rl").signal_from_target_weights

signal = signal_from_weights(actions)      # (date, ticker) scores
```

That conversion is the useful part: an RL agent's output is a weight vector per
date, which the lab treats as a score — so a FinRL run and a Kronos run are
finally comparable on IC, Sharpe and drawdown after costs.

Note the maintainers' own guidance: `FinRL` (this repo) is the educational
end-to-end framework; new production work belongs to
[FinRL-X / FinRL-Trading](https://github.com/AI4Finance-Foundation/FinRL-Trading).
`FinRL-Meta` holds the environment zoo, `ElegantRL` the algorithm layer.

## The adapter

`MultimodalRLPredictor` fuses two channels:

1. **Policy channel** — a ridge policy on price/volume/regime features
   (`ret_1`, `ret_5`, `ret_20`, `vol_20`, `ma_gap_20`, `volume_z_20`,
   `volume_ratio_5`, `cs_mom_rank_5`, `mkt_ret_5`, `mkt_vol_20`, `breadth_5`).
   This stands in for the RL observation vector → action mapping and is fitted
   per fold.
2. **Text channel** — a sentiment series in `[-1, 1]`, either supplied directly
   (`attach_sentiment`) or computed from headlines with FinGPT
   (`attach_headlines` + `use_fingpt=True`).

The final score is `(1 − w)·policy + w·standardized(text)` with
`w = sentiment_weight` (default 0.5), so the text channel can be inspected and
ablated independently — that ablation (`w = 0`) is the first thing to run before
believing the multimodal claim.

### The offline fallback

`backend="ridge-policy"`. With no LLM weights and no headlines, the text channel
is absent and the score is the policy channel alone. It is a behaviour-cloned
stand-in for an RL agent, not an RL agent: no reward, no environment, no
exploration.

## Practical notes

* **Text data is the hard part.** A sentiment score is only as good as the
  timestamp alignment of its headlines. A news item at 16:05 belongs to the next
  trading day's signal — aligning it to the same close is instant look-ahead.
* **Latency and cost.** An LLM call per ticker per day does not scale to a
  500-name universe; batch overnight and score the *next* session.
* **RL reproducibility.** DRL results are seed-sensitive and reward-shaped. Log
  the environment config, seeds and reward function, or the Sharpe number is not
  reproducible.
* **Reward hacking.** Maximising P&L in a simulator with 5 bps costs and no
  impact invites degenerate high-turnover policies; the cost model in
  `core/backtest.py` exists to make that visible.
* **Look-ahead in LLM training data.** A 2024-era LLM has read 2023 news; a
  backtest whose "sentiment" comes from a model trained after the test period is
  contaminated in a way no splitter can fix. Use as-of models or clearly dated
  evaluation.

## References

```bibtex
@inproceedings{yang2023fingpt,
  title     = {FinGPT: Open-Source Financial Large Language Models},
  author    = {Yang, Hongyang and Liu, Xiao-Yang and Wang, Christina Dan},
  booktitle = {FinLLM Symposium at IJCAI},
  year      = {2023}
}
@article{liu2020finrl,
  title   = {FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance},
  author  = {Liu, Xiao-Yang and Yang, Hongyang and Chen, Qian and Zhang, Runjia and Yang, Liuqing and Xiao, Bowen and Wang, Christina Dan},
  journal = {SSRN / ICAIF-2020 Deep RL in Finance workshop},
  year    = {2020}
}
```
