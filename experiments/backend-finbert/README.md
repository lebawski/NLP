# Experiment backend: FinBERT sentiment

Same REST API contract as the main project (`/analyze`, `/trends`, `/themes`), but defaults to:

`ProsusAI/finbert` (financial-domain pre-training; useful contrast vs Twitter-style models).

## Seed data

Startup loads [`data/sample_reviews.json`](data/sample_reviews.json).

## Run

```powershell
cd experiments/backend-finbert
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8002
```

Override model:

```powershell
set SENTIMENT_MODEL=ProsusAI/finbert
```

API docs: <http://127.0.0.1:8002/docs>

Frontend:

```env
VITE_API_URL=http://127.0.0.1:8002
```
