import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.sentiment import analyze_text, initialize_model
from app.themes import bigram_counts, complaint_topic_counts, keyword_counts

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_PATH = DATA_DIR / "sample_reviews.json"

# In-memory store: seeded from sample_reviews.json on startup (reproducible for experiments)
_history: list = []


def _load_sample() -> list[dict]:
    if not SAMPLE_PATH.exists():
        return []
    with SAMPLE_PATH.open(encoding="utf-8") as f:
        return json.load(f)


class ReviewItem(BaseModel):
    review: str = Field(..., min_length=1)
    date: str | None = None


class AnalyzeRequest(BaseModel):
    reviews: list[ReviewItem] = Field(..., min_length=1)


class StoredReview(BaseModel):
    review: str
    date: str | None
    sentiment: str
    polarity: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_model()
    sample = _load_sample()
    for row in sample:
        s, p = analyze_text(row["review"])
        _history.append(
            StoredReview(
                review=row["review"],
                date=row.get("date"),
                sentiment=s,
                polarity=p,
            )
        )
    yield


app = FastAPI(
    title="Review Sentiment API (BERTweet experiment)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "variant": "bertweet"}


@app.get("/sample-reviews")
def sample_reviews():
    return _load_sample()


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    global _history
    results: list[dict] = []
    batch: list[StoredReview] = []

    for item in req.reviews:
        text = item.review.strip()
        if not text:
            continue
        sentiment, polarity = analyze_text(text)
        row = StoredReview(
            review=text,
            date=item.date,
            sentiment=sentiment,
            polarity=polarity,
        )
        batch.append(row)
        results.append(
            {
                "review": text,
                "date": item.date,
                "sentiment": sentiment,
                "polarity": round(polarity, 4),
            }
        )

    if not results:
        raise HTTPException(status_code=400, detail="No non-empty reviews to analyze.")

    _history.extend(batch)
    return {"results": results, "count": len(results)}


@app.get("/trends")
def trends():
    if not _history:
        return {
            "by_date": [],
            "totals": {"positive": 0, "negative": 0, "neutral": 0},
        }

    by_date: dict[str, dict[str, int]] = {}
    totals = {"positive": 0, "negative": 0, "neutral": 0}

    for r in _history:
        totals[r.sentiment] = totals.get(r.sentiment, 0) + 1
        key = r.date or "unknown"
        bucket = by_date.setdefault(key, {"positive": 0, "negative": 0, "neutral": 0})
        bucket[r.sentiment] = bucket.get(r.sentiment, 0) + 1

    series = [
        {
            "date": d,
            "positive": v.get("positive", 0),
            "negative": v.get("negative", 0),
            "neutral": v.get("neutral", 0),
        }
        for d, v in sorted(by_date.items(), key=lambda x: x[0])
    ]

    return {"by_date": series, "totals": totals}


@app.get("/themes")
def themes(top_keywords: int = 12, top_phrases: int = 10):
    texts = [r.review for r in _history]

    if not texts:
        sample = _load_sample()
        texts = [r["review"] for r in sample]

    if not texts:
        return {"keywords": [], "phrases": [], "complaint_topics": []}

    return {
        "keywords": keyword_counts(texts, top_k=top_keywords),
        "phrases": bigram_counts(texts, top_k=top_phrases),
        "complaint_topics": complaint_topic_counts(texts),
    }
