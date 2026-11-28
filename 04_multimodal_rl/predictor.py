"""Multimodal + reinforcement-learning stack: FinGPT (text) x FinRL (policy).

Two independent open-source projects are combined here, because on their own
each is half of a trading system:

* **FinGPT** – https://github.com/AI4Finance-Foundation/FinGPT (MIT),
  open financial LLMs.  Papers: *FinGPT: Open-Source Financial Large Language
  Models* (arXiv:2306.06031, IJCAI 2023 FinLLM) and the instruction-tuning
  benchmark (NeurIPS 2023 workshop).  Its sentiment models
  (``FinGPT/fingpt-sentiment_llama2-13b_lora`` and friends) turn headlines and
  filings into a polarity score; the Forecaster demo
  (``fingpt/FinGPT_Forecaster``) turns a price + news prompt into a
  direction/magnitude answer.
* **FinRL** – https://github.com/AI4Finance-Foundation/FinRL (MIT), *FinRL: A
  Deep Reinforcement Learning Library for Automated Stock Trading*
  (arXiv:2011.09607, ICAIF 2020 workshop).  Gym-style market environments
  (``StockTradingEnv``) plus DRL agents (PPO/A2C/SAC through Stable-Baselines3,
  ``ElegantRL``, RLlib) that output *target portfolio weights* per step.  The
  project has moved to **FinRL-X / FinRL-Trading** for production use; this
  repo (``FinRL``) remains the educational train-test-trade framework.

Why the pairing matters
-----------------------
A price-only RL agent optimises P&L, not beliefs about *why* a name should
move; an LLM sentiment head produces beliefs with no position sizing or cost
model.  Fusing them – sentiment as an observation feature, the RL policy as the
position sizer – is the arrangement this module makes explicit:

    sentiment (FinGPT) --\
                          >-- combined score --> weights --> core.backtest
    price/vol features --/

This file provides
------------------
* :class:`FinGPTScorer` – thin adapter that scores text with a FinGPT
  sentiment checkpoint (requires ``transformers`` + ``peft``; raises a clear
  error when absent).
* :class:`MultimodalRLPredictor` – the lab adapter.  Price/volatility/regime
  features stand in for the RL observation vector and a ridge policy maps them
  to an expected return; FinGPT sentiment (if supplied) is blended in with
  ``sentiment_weight``.  Without the LLM weights the text channel is simply
  absent and the score is the price-policy score.
* :func:`signal_from_target_weights` – convert FinRL's ``date x ticker`` target
  weights into the ``(date, ticker)`` score the lab consumes, so an actual
  FinRL run can be scored on the exact same walk-forward folds.

FinRL wiring (documented, not run by the offline benchmark)
-----------------------------------------------------------
    pip install finrl stable-baselines3
    from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
    from finrl.agents.stablebaselines3.models import DRLAgent

    env = StockTradingEnv(df=price_df, stock_dim=..., hmax=100, initial_amount=1e6,
                          buy_cost_pct=1e-3, sell_cost_pct=1e-3, ...)
    agent = DRLAgent(env=env).get_model("ppo")
    trained = agent.train(agent.get_model("ppo"), total_timesteps=100_000)
    actions = DRLAgent.DRL_prediction(model=trained, environment=env)
    signal = signal_from_target_weights(actions)   # feed into core.backtest
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

import core.base as base
from core.base import DATE_LEVEL, TICKER_LEVEL, BaseStockPredictor, RidgeFallback

POLICY_FEATURES = [
    "ret_1",
    "ret_5",
    "ret_20",
    "vol_20",
    "ma_gap_20",
    "volume_z_20",
    "volume_ratio_5",
    "cs_mom_rank_5",
    "mkt_ret_5",
    "mkt_vol_20",
    "breadth_5",
]


class FinGPTScorer:
    """Score text with a FinGPT sentiment checkpoint (optional dependency)."""

    def __init__(
        self,
        model_id: str = "FinGPT/fingpt-sentiment_llama2-13b_lora",
        base_model_id: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 512,
    ) -> None:
        self.model_id = model_id
        self.base_model_id = base_model_id
        self.device = device
        self.max_length = max_length
        self._pipeline = None

    @classmethod
    def is_available(cls) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception:
            return False
        return True

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        if not self.is_available():
            raise ImportError(
                "FinGPTScorer needs torch + transformers (and peft for the LoRA "
                "checkpoints): `pip install -e '.[fingpt]'`"
            )
        from transformers import pipeline  # type: ignore

        # FinGPT sentiment checkpoints are LoRA adapters on a Llama base model
        # for the 13B variants; the small distilled checkpoints load directly.
        model = self.model_id
        kwargs = {"device": self.device} if self.device is not None else {}
        self._pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=model,
            truncation=True,
            max_length=self.max_length,
            **kwargs,
        )
        return self._pipeline

    @staticmethod
    def _polarity(label: str) -> float:
        text = str(label).lower()
        if any(k in text for k in ("positive", "bull", "label_2", "up")):
            return 1.0
        if any(k in text for k in ("negative", "bear", "label_0", "down")):
            return -1.0
        return 0.0

    def score_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Map headlines to polarity in ``[-1, 1]`` (``0`` = neutral/uncertain)."""

        pipe = self._load()
        results = pipe(list(texts))
        scores = []
        for item in results:
            polarity = self._polarity(item["label"])
            confidence = float(item.get("score", 1.0))
            scores.append(polarity * confidence)
        return np.asarray(scores, dtype=float)


def signal_from_target_weights(weights: pd.DataFrame) -> pd.Series:
    """Convert a FinRL ``date x ticker`` target-weight log into lab scores."""

    if not isinstance(weights, pd.DataFrame):
        raise TypeError("weights must be a DataFrame (index=date, columns=ticker)")
    frame = weights.copy()
    frame.index = pd.to_datetime(frame.index)
    frame.index.name = DATE_LEVEL
    frame.columns.name = TICKER_LEVEL
    stacked = frame.stack(future_stack=True) if hasattr(frame, "stack") else frame.stack()
    stacked.index = stacked.index.set_names([DATE_LEVEL, TICKER_LEVEL])
    return stacked.astype(float).rename("score")


class MultimodalRLPredictor(BaseStockPredictor):
    """Sentiment (FinGPT) + price-policy (FinRL-style) fused predictor."""

    name = "FinGPT x FinRL (multimodal, RL policy)"
    backend = "ridge-policy"
    notes = (
        "FinGPT sentiment blended with a price/volatility policy score; "
        "accepts FinRL target-weight logs and FinGPT text scores."
    )

    def __init__(
        self,
        horizon: int = 1,
        sentiment: Optional[pd.Series] = None,
        headlines: Optional[pd.DataFrame] = None,
        sentiment_weight: float = 0.5,
        use_fingpt: bool = False,
        fingpt_model_id: str = "FinGPT/fingpt-sentiment_llama2-13b_lora",
        device: Optional[str] = None,
        alpha: float = 1.0,
        use_pretrained: bool = False,
        random_state: int = 0,
    ) -> None:
        super().__init__(horizon=horizon, random_state=random_state)
        self.sentiment = sentiment
        self.headlines = headlines
        self.sentiment_weight = float(sentiment_weight)
        self.use_fingpt = bool(use_fingpt)
        self.fingpt_model_id = fingpt_model_id
        self.device = device
        self.alpha = float(alpha)
        self._ridge: Optional[RidgeFallback] = None
        self._fill: Optional[pd.Series] = None
        self._scorer: Optional[FinGPTScorer] = None
        self._text_scores: Optional[pd.Series] = None

    # ------------------------------------------------------------- capability
    @classmethod
    def is_available(cls) -> bool:
        return FinGPTScorer.is_available()

    # ---------------------------------------------------------------- inputs
    def attach_sentiment(self, sentiment: pd.Series) -> "MultimodalRLPredictor":
        """Attach pre-computed sentiment (``(date, ticker)`` -> [-1, 1])."""

        self.sentiment = sentiment.astype(float)
        return self

    def attach_headlines(self, headlines: pd.DataFrame) -> "MultimodalRLPredictor":
        """Attach raw text rows with columns ``date``, ``ticker``, ``text``."""

        required = {"date", "ticker", "text"}
        if not required <= set(headlines.columns):
            raise ValueError(f"headlines needs columns {sorted(required)}")
        self.headlines = headlines
        return self

    def _score_headlines(self) -> pd.Series:
        if self._text_scores is not None:
            return self._text_scores
        if self.headlines is None or self.headlines.empty:
            return pd.Series(dtype=float)
        if self._scorer is None:
            self._scorer = FinGPTScorer(model_id=self.fingpt_model_id, device=self.device)
        scores = self._scorer.score_texts(self.headlines["text"].tolist())
        frame = self.headlines[["date", "ticker"]].copy()
        frame["text_score"] = scores
        frame["date"] = pd.to_datetime(frame["date"])
        grouped = frame.groupby(["date", "ticker"])["text_score"].mean()
        grouped.index = grouped.index.set_names([DATE_LEVEL, TICKER_LEVEL])
        self._text_scores = grouped
        return grouped

    def _sentiment_series(self, features: pd.DataFrame) -> pd.Series:
        if self.sentiment is not None and len(self.sentiment):
            combined = self.sentiment
        elif self.use_fingpt and self.headlines is not None:
            combined = self._score_headlines()
        else:
            combined = pd.Series(dtype=float)
        if combined.empty:
            return pd.Series(0.0, index=features.index, name="sentiment")
        return combined.reindex(features.index).fillna(0.0).rename("sentiment")

    # ------------------------------------------------------------------- fit
    def fit(self, features: pd.DataFrame, target: pd.Series) -> "MultimodalRLPredictor":
        base.validate_panel(features)
        y = pd.to_numeric(target.reindex(features.index), errors="coerce")
        X = self._design(features)
        self._fill = X.median(numeric_only=True).fillna(0.0)
        self._ridge = RidgeFallback(alpha=self.alpha).fit(X.fillna(self._fill), y)
        self.backend = "ridge-policy+fingpt" if (
            self.sentiment is not None and len(self.sentiment)
        ) or (self.use_fingpt and self.headlines is not None) else "ridge-policy"
        self._train_index = features.index
        self._fitted = True
        return self

    # --------------------------------------------------------------- predict
    def _design(self, features: pd.DataFrame) -> pd.DataFrame:
        columns = [c for c in POLICY_FEATURES if c in features.columns]
        if not columns:
            columns = self._numeric_columns(features)[:10]
        if not columns:
            raise ValueError("no numeric feature columns available for the policy")
        X = features[columns].replace([np.inf, -np.inf], np.nan).copy()
        X["sentiment"] = self._sentiment_series(features)
        return X

    def predict(self, features: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        X = self._design(features)
        policy = self._ridge.predict(X.fillna(self._fill)).rename("score")

        if self.sentiment_weight <= 0 or "sentiment" not in X.columns:
            return policy
        text = X["sentiment"].reindex(policy.index).fillna(0.0)
        if float(text.abs().sum()) == 0.0:
            return policy

        text_signal = base.standardize_signal(
            pd.Series(text.to_numpy(), index=policy.index, name="sentiment")
        ).fillna(0.0)
        blended = (1.0 - self.sentiment_weight) * policy + self.sentiment_weight * text_signal
        return blended.rename("score")


PREDICTOR = MultimodalRLPredictor
