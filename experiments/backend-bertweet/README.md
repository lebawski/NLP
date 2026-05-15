# Experiment backend: BERTweet sentiment

Same REST API contract as the main project (`/analyze`, `/trends`, `/themes`), but defaults to:

`finiteautomata/bertweet-base-sentiment-analysis`

## Seed data

Startup loads [`data/sample_reviews.json`](data/sample_reviews.json) (JSON seeding for reproducible comparisons).

## Run

```powershell
cd experiments/backend-bertweet
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Override model:

```powershell
set SENTIMENT_MODEL=finiteautomata/bertweet-base-sentiment-analysis
```

API docs: <http://127.0.0.1:8001/docs>

Point the frontend at this backend:

```env
VITE_API_URL=http://127.0.0.1:8001
```
