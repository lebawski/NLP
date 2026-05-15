"""Agreement and correlation metrics between model outputs (and optional gold labels)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

LABELS = ("negative", "neutral", "positive")
LABEL_TO_IDX = {lab: i for i, lab in enumerate(LABELS)}

# Same aliases as experiments/model-comparison/hf_sentiment.py (pos/neg/neu)
_LABEL_ALIASES = {
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "pos": "positive",
    "neg": "negative",
    "neu": "neutral",
}


def normalize_sentiment_label(s: str) -> str:
    key = (s or "").strip().lower()
    if key in _LABEL_ALIASES:
        return _LABEL_ALIASES[key]
    if key in LABEL_TO_IDX:
        return key
    raise ValueError(f"Unknown sentiment label: {s!r}; expected one of {LABELS} or pos/neg/neu")


def encode_sentiments(series: list[str]) -> np.ndarray:
    out = []
    for s in series:
        canonical = normalize_sentiment_label(s)
        out.append(LABEL_TO_IDX[canonical])
    return np.array(out, dtype=int)


def pairwise_metrics(
    labels_a: list[str],
    labels_b: list[str],
    name_a: str,
    name_b: str,
) -> dict[str, Any]:
    ya = encode_sentiments(labels_a)
    yb = encode_sentiments(labels_b)
    agreement = float(np.mean(ya == yb))
    kappa = float(cohen_kappa_score(ya, yb))
    cm = confusion_matrix(ya, yb, labels=[0, 1, 2])
    return {
        "pair": f"{name_a}_vs_{name_b}",
        "percent_agreement": agreement,
        "cohens_kappa": kappa,
        "confusion_matrix_rows_are_reference": name_a,
        "confusion_matrix_cols_are_other": name_b,
        "labels_order": list(LABELS),
        "confusion_matrix": cm.tolist(),
    }


def polarity_correlations(
    pol_a: list[float],
    pol_b: list[float],
    name_a: str,
    name_b: str,
) -> dict[str, Any]:
    a = np.array(pol_a, dtype=float)
    b = np.array(pol_b, dtype=float)
    pear_r, pear_p = pearsonr(a, b)
    spear_r, spear_p = spearmanr(a, b)
    return {
        "pair": f"{name_a}_vs_{name_b}",
        "pearson_r": float(pear_r),
        "pearson_p": float(pear_p),
        "spearman_r": float(spear_r),
        "spearman_p": float(spear_p),
    }


def label_distribution(labels: list[str]) -> dict[str, Any]:
    counts = {lab: 0 for lab in LABELS}
    for s in labels:
        key = normalize_sentiment_label(s)
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values()) or 1
    pct = {k: counts[k] / total for k in LABELS}
    return {"counts": counts, "fraction": pct}


def polarity_summary(values: list[float]) -> dict[str, float]:
    arr = np.array(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def gold_metrics(true_labels: list[str], pred_labels: list[str]) -> dict[str, float]:
    y_true = encode_sentiments(true_labels)
    y_pred = encode_sentiments(pred_labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
    }
