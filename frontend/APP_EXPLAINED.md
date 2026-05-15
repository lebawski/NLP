# Customer Review Sentiment App - Explained

This project is a full-stack web app for analyzing customer review sentiment and visualizing trends.

## What the app does

- Accepts customer reviews (from UI input or sample JSON)
- Classifies each review as `positive`, `neutral`, or `negative` using a Hugging Face sentiment model
- Aggregates results over time
- Extracts frequent keywords and phrases as lightweight themes
- Displays insights on a dashboard with charts

## Project structure

- `backend/` - FastAPI server
- `frontend/` - React + Vite client
- `backend/data/sample_reviews.json` - Starter review dataset

## Backend overview (FastAPI)

Main backend entrypoint: `backend/app/main.py`

### Data model

The backend stores analyzed reviews in memory (`_history`) with:

- `review` (text)
- `date`
- `sentiment`
- `polarity`

On startup, it reads `sample_reviews.json`, analyzes those reviews, and seeds `_history`.

### Sentiment model

File: `backend/app/sentiment.py`

- Uses Transformers model: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- Loads tokenizer/model once at startup (`initialize_model()`)
- `analyze_text()` returns:
  - `sentiment`: top predicted label
  - `polarity`: `P(positive) - P(negative)` clamped to `[-1, 1]`

### Theme extraction

File: `backend/app/themes.py`

- `keyword_counts(...)` -> frequent words (after basic stopword filtering)
- `bigram_counts(...)` -> frequent two-word phrases
- `topic_groups_by_sentiment(...)` -> terms grouped by sentiment

## API endpoints

### `POST /analyze`

Analyzes a list of reviews and appends results to in-memory history.

Request body:

```json
{
  "reviews": [
    { "review": "Great product, I love it!", "date": "2024-01-01" }
  ]
}
```

Response includes each review with sentiment + polarity.

### `GET /trends`

Returns:

- `totals` -> overall counts for positive/negative/neutral
- `by_date` -> per-date sentiment counts

### `GET /themes`

Returns:

- `keywords`
- `phrases`
- `lda_topics` (kept for UI compatibility; currently sentiment-grouped themes)

### `GET /sample-reviews`

Returns the raw sample dataset JSON.

## Frontend overview (React)

Main app: `frontend/src/App.jsx`

### Pages

- `Dashboard` (`frontend/src/pages/Dashboard.jsx`)
  - Pie chart: sentiment distribution
  - Line chart: trend over time
  - Bar charts: frequent keywords and phrases
  - Theme chips grouped by sentiment
- `Analyze` (`frontend/src/pages/Analyze.jsx`)
  - Text area input (one review per line, or JSON array)
  - Submit button to call `POST /analyze`
  - Per-review sentiment result list

### API integration

File: `frontend/src/api.js`

- Uses `VITE_API_URL` if set
- Defaults to `http://127.0.0.1:8000`

## How data flows

1. User submits reviews in Analyze page
2. Frontend sends reviews to `POST /analyze`
3. Backend predicts sentiment and updates `_history`
4. Dashboard fetches `/trends` and `/themes`
5. Charts update with latest aggregated insights

## Run instructions

## Backend

```bat
cd c:\NLP\backend
python -m pip install --user -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs: <http://127.0.0.1:8000/docs>

## Frontend

```bat
cd c:\NLP\frontend
npm install
npm run dev
```

Open: <http://localhost:5173>

## Notes and limitations

- `_history` is in memory only; restarting backend resets runtime-added reviews
- First backend run may be slower due to model download
- Editing `sample_reviews.json` requires backend restart to reseed startup data
- Theme extraction is lightweight (keyword/phrase based), not full topic modeling

## Suggested future improvements

- Persist reviews in a database (SQLite/Postgres)
- Add user authentication
- Add batch upload (CSV/Excel)
- Add model confidence display and filtering
- Add test suite for API and UI
