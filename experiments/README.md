# Sentiment model experiments

This folder adds **two alternate FastAPI backends** (same API as the main app, JSON-seeded) and a **comparison toolkit** for scoring the same reviews with three Hugging Face models.

## Layout

| Path | Purpose |
|------|---------|
| [`backend-bertweet/`](backend-bertweet/) | Default model `finiteautomata/bertweet-base-sentiment-analysis`; run on port **8001** (see README). |
| [`backend-finbert/`](backend-finbert/) | Default model `ProsusAI/finbert`; run on port **8002** (see README). |
| [`model-comparison/`](model-comparison/) | Runs Cardiff + BERTweet + FinBERT sequentially; writes CSV / JSON / Markdown metrics. |

The **main project** backend (`../../backend/`) continues to use **`cardiffnlp/twitter-roberta-base-sentiment-latest`** when `SENTIMENT_MODEL` is unset.

## Seed data

Experiment APIs load **`data/sample_reviews.json`** inside each backend folder (copied from the main sample set). This keeps dashboards reproducible without PostgreSQL.

## Comparison workflow

1. Install deps in [`model-comparison/requirements.txt`](model-comparison/requirements.txt).
2. Run:

```powershell
cd model-comparison
python run_comparison.py
```

3. Open `model-comparison/outputs/comparison_report.md` and `per_review_scores.csv`.

Optional: `--input your.json` or `--input your.csv` with a `review` column; add `--gold-column label_name` for accuracy/F1.

## Models (all open on Hugging Face Hub)

- **Cardiff** — `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **BERTweet** — `finiteautomata/bertweet-base-sentiment-analysis`
- **FinBERT** — `ProsusAI/finbert` (financial-domain pre-training; useful contrast)

First run downloads model weights (large files).

## Metrics interpretation

- **Cohen’s κ**: agreement corrected for chance; higher is better (1 = perfect).
- **Percent agreement**: fraction of rows where both models pick the same label.
- **Polarity correlation**: how similar `P(positive) − P(negative)` scores are between models (Pearson / Spearman).

Without gold labels, these measure **consensus across models**, not ground-truth accuracy.
