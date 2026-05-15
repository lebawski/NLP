from contextlib import asynccontextmanager
import os
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

from app.ner import extract_entities, initialize_ner, ner_summary
from app.sentiment import analyze_text, analyze_vader, initialize_model
from app.themes import bigram_counts, complaint_topic_counts, keyword_counts, lda_topics

DB_USER = os.environ.get("DB_USER", "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "password123")
DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_PORT = os.environ.get("DB_PORT", "5432")
DB_NAME = os.environ.get("DB_NAME", "data_warehouse")
DB_TABLE = os.environ.get("DB_TABLE", "fact_satisfaction_survey")
DB_COMMENT_COLUMN = os.environ.get("DB_COMMENT_COLUMN", "comment_text")
SEED_LIMIT = int(os.environ.get("SEED_LIMIT", "5000"))


def _database_url() -> str:
    override = os.environ.get("DATABASE_URL")
    if override:
        return override
    return f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


def _safe_identifier(value: str, default: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value or ""):
        return value
    return default


# Path to pre-processed clean reviews (Phase 2 output)
_CLEAN_CSV = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "preprocessing", "clean", "reviews_clean.csv"
)


def _load_from_csv() -> list[dict]:
    """Load reviews from the Phase-2 preprocessed CSV as fallback."""
    import csv

    path = os.path.normpath(_CLEAN_CSV)
    if not os.path.exists(path):
        return []
    rows: list[dict] = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            review = (row.get("review_clean") or row.get("review") or "").strip()
            if review:
                rows.append({"review": review, "date": row.get("date")})
            if len(rows) >= SEED_LIMIT:
                break
    return rows


def _load_seed_reviews() -> list[dict]:
    """
    Load startup reviews: try PostgreSQL first, then fall back to clean CSV.
    Returns rows in the shape [{"review": "...", "date": "..."}, ...]
    """
    try:
        engine = create_engine(_database_url())
        table_name = _safe_identifier(DB_TABLE, "fact_satisfaction_survey")
        comment_col = _safe_identifier(DB_COMMENT_COLUMN, "comment_text")
        sql = text(
            f"""
            SELECT {comment_col} AS review
            FROM {table_name}
            WHERE {comment_col} IS NOT NULL
              AND btrim({comment_col}) <> ''
            LIMIT :limit
            """
        )
        with engine.connect() as conn:
            rows = conn.execute(sql, {"limit": SEED_LIMIT}).mappings().all()
        result = [{"review": r["review"], "date": None} for r in rows]
        if result:
            return result
    except Exception:
        pass
    return _load_from_csv()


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
    vader_sentiment: str = "neutral"
    vader_polarity: float = 0.0


# In-memory store: seeded from PostgreSQL on startup
_history: list[StoredReview] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_model()
    initialize_ner()
    try:
        sample = _load_seed_reviews()
        for row in sample:
            s, p = analyze_text(row["review"])
            vs, vp = analyze_vader(row["review"])
            _history.append(
                StoredReview(
                    review=row["review"],
                    date=row.get("date"),
                    sentiment=s,
                    polarity=p,
                    vader_sentiment=vs,
                    vader_polarity=vp,
                )
            )
        print(f"Seeded {len(_history)} reviews (PostgreSQL or CSV).")
    except Exception as e:
        print(f"Could not seed reviews: {e}")
    yield


app = FastAPI(title="Review Sentiment API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/sample-reviews")
def sample_reviews():
    return _load_seed_reviews()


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
        vader_sentiment, vader_polarity = analyze_vader(text)
        row = StoredReview(
            review=text,
            date=item.date,
            sentiment=sentiment,
            polarity=polarity,
            vader_sentiment=vader_sentiment,
            vader_polarity=vader_polarity,
        )
        batch.append(row)
        results.append(
            {
                "review": text,
                "date": item.date,
                "sentiment": sentiment,
                "polarity": round(polarity, 4),
                "vader_sentiment": vader_sentiment,
                "vader_polarity": vader_polarity,
                "entities": extract_entities(text),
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
def themes(top_keywords: int = 12, top_phrases: int = 10, n_topics: int = 8):
    texts = [r.review for r in _history]

    if not texts:
        sample = _load_seed_reviews()
        texts = [r["review"] for r in sample]

    if not texts:
        return {"keywords": [], "phrases": [], "complaint_topics": [], "lda_topics": []}

    return {
        "keywords": keyword_counts(texts, top_k=top_keywords),
        "phrases": bigram_counts(texts, top_k=top_phrases),
        "complaint_topics": complaint_topic_counts(texts),
        "lda_topics": lda_topics(texts, n_topics=n_topics),
    }


@app.get("/ner")
def ner(top_k: int = 20):
    """Named Entity Recognition summary over all stored reviews."""
    texts = [r.review for r in _history]
    if not texts:
        sample = _load_seed_reviews()
        texts = [r["review"] for r in sample]
    return ner_summary(texts, top_k=top_k)
