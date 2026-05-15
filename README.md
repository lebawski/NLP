# Customer review sentiment (full stack)

Small demo app: **FastAPI** backend with **Hugging Face Transformers** sentiment (**RoBERTa** fine-tuned on Twitter-style text) plus lightweight **keyword / bigram extraction** and **sentiment-grouped theme terms**, and a **React (Vite)** dashboard with **Recharts** and **Tailwind CSS**.

## Project layout

- `backend/` — Python API (`/analyze`, `/trends`, `/themes`)
- `frontend/` — React UI (dashboard + analyze page)
- `backend/data/sample_reviews.json` — bundled sample reviews (also loaded into memory when the API starts)

## Prerequisites

- Python **3.10–3.13** recommended (PyTorch wheels may be missing on very new Python builds)
- Node.js **18+** (includes `npm`; the `npm` command must be available in your terminal `PATH`)
- First backend start **downloads the model** (~hundreds of MB) from Hugging Face

## Run locally

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Optional: use another checkpoint (must be a 3-class `positive` / `negative` / `neutral` config):

```powershell
set SENTIMENT_MODEL=cardiffnlp/twitter-roberta-base-sentiment-latest
```

API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 2. Frontend (new terminal)

```powershell
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

### 3. Point the UI at a different API (optional)

Create `frontend/.env`:

```env
VITE_API_URL=http://127.0.0.1:8000
```

## API summary

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/analyze` | Body: `{ "reviews": [ { "review": "...", "date": "YYYY-MM-DD" } ] }` — returns per-review sentiment and appends to in-memory history |
| `GET` | `/trends` | Aggregated counts by date + overall totals |
| `GET` | `/themes` | Query params: `top_keywords`, `top_phrases` — keyword bar data, frequent bigrams, and sentiment-grouped theme terms (`lda_topics` key kept for the UI contract) |
| `GET` | `/sample-reviews` | Raw JSON dataset |

On startup, the server loads the sentiment model, then analyzes the sample file and seeds history so the **Dashboard** charts work immediately.

## Notes

- Sentiment labels come from the model’s **argmax** over `negative` / `neutral` / `positive`. **`polarity`** in the API is `P(positive) − P(negative)`, clamped to **[-1, 1]** (handy for charts; not the old TextBlob score).
- **Themes** combine keyword counts, frequent two-word phrases, and per-sentiment salient terms; add more reviews via **Analyze** to enrich the charts.
