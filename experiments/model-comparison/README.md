# Model comparison (Cardiff vs BERTweet vs FinBERT)

Runs the **same inference contract** as the main backend (`sentiment` + `polarity` from softmax) for three Hugging Face checkpoints, sequentially, and writes reports.

## Models

| Short name | Hugging Face id |
|------------|-----------------|
| `cardiff` | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| `bertweet` | `finiteautomata/bertweet-base-sentiment-analysis` |
| `finbert` | `ProsusAI/finbert` |

## Setup

```powershell
cd experiments/model-comparison
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Default input: repo `backend/data/sample_reviews.json`.

```powershell
python run_comparison.py
```

Custom input (JSON array of `{ "review": "..." }` or CSV with `review` column):

```powershell
python run_comparison.py --input path\to\reviews.csv
```

Optional **gold labels** for accuracy / macro-F1 (values must be `negative`, `neutral`, or `positive`):

```powershell
python run_comparison.py --input labeled.csv --gold-column true_label
```

## Outputs (under `outputs/`)

| File | Contents |
|------|-----------|
| `per_review_scores.csv` | One row per review; columns per model for sentiment, polarity, class probs |
| `metrics.json` | Pairwise Cohen κ, agreement, polarity correlations, label distributions |
| `comparison_report.md` | Human-readable summary |
| `comparison_report.html` | Single-page HTML report (same content as above + tables); open in a browser |

## Metrics (without gold labels)

- **Percent agreement** and **Cohen’s κ** between each pair of models (treat labels as categorical).
- **Confusion matrix** between pairs (rows = first model, cols = second).
- **Polarity**: Pearson / Spearman correlation between `cardiff`, `bertweet`, `finbert` polarity scores.

With `--gold-column`, adds **accuracy** and **macro-F1** per model vs gold.
