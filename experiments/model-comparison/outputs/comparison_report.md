# Sentiment model comparison

- Input: `C:\NLP\backend\data\sample_reviews.json`
- Reviews scored: **6**

## Models

- **cardiff**: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **bertweet**: `finiteautomata/bertweet-base-sentiment-analysis`
- **finbert**: `ProsusAI/finbert`

## Label distribution (fraction)

### cardiff
- negative: 0.667
- neutral: 0.000
- positive: 0.333

### bertweet
- negative: 0.667
- neutral: 0.000
- positive: 0.333

### finbert
- negative: 0.333
- neutral: 0.500
- positive: 0.167

## Pairwise agreement (no gold labels)

- **cardiff_vs_bertweet**: agreement=1.000, Cohen κ=1.000
- **cardiff_vs_finbert**: agreement=0.500, Cohen κ=0.308
- **bertweet_vs_finbert**: agreement=0.500, Cohen κ=0.308

Confusion matrices (rows = first model, cols = second) use label order negative, neutral, positive.

## Polarity correlation

- **cardiff_vs_bertweet**: Pearson r=0.990, Spearman ρ=0.943
- **cardiff_vs_finbert**: Pearson r=0.881, Spearman ρ=0.886
- **bertweet_vs_finbert**: Pearson r=0.824, Spearman ρ=0.943

## Output files

- `per_review_scores.csv`
- `metrics.json`
- `comparison_report.md`
- `comparison_report.html`
