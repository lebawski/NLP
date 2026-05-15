"""
Shared Hugging Face sentiment inference for experiments (matches main app semantics).

Returns sentiment in {positive, negative, neutral} and polarity = P(positive) - P(negative).
"""

from __future__ import annotations

import gc
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _alias_to_canonical(raw: str) -> str | None:
    """Map checkpoint-specific label strings to negative | neutral | positive."""
    x = (raw or "").strip().lower()
    if x in ("positive", "pos", "label_pos"):
        return "positive"
    if x in ("negative", "neg", "label_neg"):
        return "negative"
    if x in ("neutral", "neu", "label_neu"):
        return "neutral"
    return None


def _collapse_probs(raw: dict[str, float]) -> dict[str, float]:
    """Merge probabilities when models use pos/neg/neu instead of full names."""
    out = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for lab, pr in raw.items():
        c = _alias_to_canonical(lab)
        if c is not None:
            out[c] += float(pr)
        else:
            # Unknown token (e.g. legacy label); skip mass so sum may be <1
            continue
    return out


class SentimentSession:
    """Load one model at a time; call unload() between models to save RAM."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer: AutoTokenizer | None = None
        self.model: AutoModelForSequenceClassification | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.eval()

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(self, text: str) -> dict[str, Any]:
        self.load()
        assert self.model is not None and self.tokenizer is not None

        t = (text or "").strip()
        if not t:
            return {
                "sentiment": "neutral",
                "polarity": 0.0,
                "prob_positive": 0.0,
                "prob_negative": 0.0,
                "prob_neutral": 0.0,
            }

        inputs = self.tokenizer(
            t,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=False,
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

        id2label = self.model.config.id2label
        n = probs.shape[0]
        labels: list[str] = []
        for i in range(n):
            raw = id2label.get(i) if hasattr(id2label, "get") else id2label[i]
            if raw is None and hasattr(id2label, "get"):
                raw = id2label.get(str(i))
            labels.append(str(raw).lower())

        raw_p = {labels[i]: float(probs[i]) for i in range(len(labels))}
        p = _collapse_probs(raw_p)

        sentiment = max(p, key=p.get)
        polarity = p["positive"] - p["negative"]
        polarity = max(-1.0, min(1.0, float(polarity)))

        return {
            "sentiment": sentiment,
            "polarity": polarity,
            "prob_positive": float(p["positive"]),
            "prob_negative": float(p["negative"]),
            "prob_neutral": float(p["neutral"]),
        }
