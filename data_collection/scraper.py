"""
Phase 1 — Data Collection
Scrapes airline customer reviews from Skytrax (airlinequality.com).
No authentication required. Uses requests + BeautifulSoup as required by the course spec.

Usage:
    python scraper.py                          # all 5 airlines, 5 pages each
    python scraper.py --max-pages 1            # quick test (~100 reviews/airline)
    python scraper.py --airlines british-airways emirates --max-pages 3
    python scraper.py --output-dir ./raw

Outputs (in --output-dir):
    reviews.csv           — full dataset with all fields
    reviews.json          — backend-compatible [{review, date}, ...] format
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

AIRLINES: dict[str, str] = {
    "british-airways": "British Airways",
    "emirates": "Emirates",
    "ryanair": "Ryanair",
    "air-france": "Air France",
    "lufthansa": "Lufthansa",
}

BASE_URL = "https://www.airlinequality.com/airline-reviews/{slug}/page/{page}/?pagesize=100"

DELAY_SECONDS = 2.0  # polite crawl delay between requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-GB,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

CSV_COLUMNS = [
    "airline",
    "title",
    "review",
    "date",
    "author",
    "rating",
    "verified",
    "seat_type",
    "traveller_type",
    "route",
    "aircraft",
    "recommended",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ORDINAL_RE = re.compile(r"(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_VERIFIED_RE = re.compile(
    r"^\s*[✅☑]?\s*(?:Not\s+)?(?:Trip\s+)?Verified\s*\|?\s*", re.IGNORECASE
)


def _parse_date(raw: str) -> str:
    """Convert '13th May 2026' → '2026-05-13', or return raw on failure."""
    cleaned = _ORDINAL_RE.sub(r"\1", raw.strip())
    for fmt in ("%d %B %Y", "%B %Y", "%d %b %Y"):
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw.strip()


def _parse_author_date(h3_text: str) -> tuple[str, str]:
    """
    Parse 'T Bayne (United Kingdom) 2nd May 2026' into (author, date).
    Handles reviewer links like '34 reviews' at the start.
    """
    # Remove leading reviewer-count tokens like "34 reviews"
    text = re.sub(r"^\d+\s+reviews\s*", "", h3_text.strip(), flags=re.IGNORECASE)
    # Match: "Name (Country) Date"
    match = re.match(r"^(.+?)\s*\([^)]+\)\s*(.+)$", text)
    if match:
        author = match.group(1).strip()
        date_raw = match.group(2).strip()
        return author, _parse_date(date_raw)
    # Fallback: just take the whole text as author
    return text.strip(), ""


def _parse_rating(article: BeautifulSoup) -> int | None:
    """Extract the overall X/10 rating from an article element."""
    # Try: <span class="rating-10"><span>8</span>/10</span>
    wrapper = article.find("span", class_="rating-10")
    if not wrapper:
        # Try: <div class="rating-10">…</div>
        wrapper = article.find(class_="rating-10")
    if wrapper:
        inner = wrapper.find("span")
        if inner:
            try:
                return int(inner.get_text(strip=True))
            except ValueError:
                pass
        # Fallback: parse raw text like "8/10"
        text = wrapper.get_text(strip=True)
        m = re.search(r"(\d+)\s*/\s*10", text)
        if m:
            return int(m.group(1))
    return None


def _parse_metadata(article: BeautifulSoup) -> dict[str, str]:
    """Extract key→value pairs from the review-ratings table (text cells only)."""
    meta: dict[str, str] = {}
    table = article.find("table", class_="review-ratings")
    if not table:
        return meta
    for row in table.find_all("tr"):
        header = row.find("td", class_="review-rating-header")
        # Only grab value cells that are plain text (skip star-rating cells)
        value = row.find("td", class_="review-value")
        if header and value:
            key = header.get_text(strip=True)
            val = value.get_text(strip=True)
            if val:
                meta[key] = val
    return meta


def _parse_article(article: BeautifulSoup, airline_name: str) -> dict | None:
    """Parse one <article> review block into a flat dict. Returns None on parse failure."""
    try:
        # Title
        title_tag = article.find("h2", class_="text_header")
        title = title_tag.get_text(strip=True).strip('"').strip() if title_tag else ""

        # Author + posting date
        h3 = article.find("h3", class_="text_sub_header")
        if h3:
            author, date = _parse_author_date(h3.get_text(strip=True))
        else:
            author, date = "", ""

        # Review body
        body_tag = article.find("div", class_="text_content")
        if not body_tag:
            body_tag = article.find("p", class_="text_content")
        review_text = ""
        if body_tag:
            review_text = body_tag.get_text(separator=" ", strip=True)
            review_text = _VERIFIED_RE.sub("", review_text).strip()

        # Skip empty reviews
        if not review_text:
            return None

        # Overall rating
        rating = _parse_rating(article)

        # Verified flag
        raw_body = body_tag.get_text() if body_tag else ""
        verified = "Trip Verified" in raw_body

        # Metadata table
        meta = _parse_metadata(article)
        seat_type = meta.get("Seat Type", "")
        traveller_type = meta.get("Type Of Traveller", "")
        route = meta.get("Route", "")
        aircraft = meta.get("Aircraft", "")
        recommended = meta.get("Recommended", "")

        return {
            "airline": airline_name,
            "title": title,
            "review": review_text,
            "date": date,
            "author": author,
            "rating": rating,
            "verified": verified,
            "seat_type": seat_type,
            "traveller_type": traveller_type,
            "route": route,
            "aircraft": aircraft,
            "recommended": recommended,
        }
    except Exception as exc:
        print(f"    [warn] Failed to parse article: {exc}")
        return None


# ---------------------------------------------------------------------------
# Scraping
# ---------------------------------------------------------------------------

def _fetch_page(url: str, session: requests.Session) -> BeautifulSoup | None:
    """GET a page and return a BeautifulSoup object, or None on error."""
    try:
        resp = session.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "lxml")
    except requests.RequestException as exc:
        print(f"    [error] Request failed for {url}: {exc}")
        return None


def scrape_airline(
    slug: str,
    max_pages: int = 5,
    session: requests.Session | None = None,
) -> list[dict]:
    """
    Scrape up to `max_pages` pages of reviews for the given airline slug.
    Returns a list of review dicts.
    """
    airline_name = AIRLINES.get(slug, slug)
    own_session = session is None
    if own_session:
        session = requests.Session()

    reviews: list[dict] = []
    seen_texts: set[str] = set()

    for page in range(1, max_pages + 1):
        url = BASE_URL.format(slug=slug, page=page)
        print(f"  [{airline_name}] page {page}/{max_pages} — {url}")

        soup = _fetch_page(url, session)
        if soup is None:
            break

        articles = soup.find_all("article", class_=lambda c: c and "comp_reviews-airline-detail" in c)
        if not articles:
            # Try generic article fallback
            articles = soup.find_all("article")

        if not articles:
            print(f"  [{airline_name}] No reviews found on page {page}, stopping.")
            break

        page_count = 0
        for article in articles:
            row = _parse_article(article, airline_name)
            if row is None:
                continue
            # Deduplicate by review text
            key = row["review"][:120]
            if key in seen_texts:
                continue
            seen_texts.add(key)
            reviews.append(row)
            page_count += 1

        print(f"  [{airline_name}] page {page}: +{page_count} reviews (total: {len(reviews)})")

        if page < max_pages:
            time.sleep(DELAY_SECONDS)

    if own_session:
        session.close()

    return reviews


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _save_csv(reviews: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(reviews)
    print(f"\nSaved CSV  → {path}  ({len(reviews)} rows)")


def _save_json_full(reviews: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reviews, f, ensure_ascii=False, indent=2)
    print(f"Saved JSON → {path}  ({len(reviews)} records)")


def _save_json_backend(reviews: list[dict], path: Path) -> None:
    """Export in the format expected by the FastAPI backend: [{review, date}, ...]"""
    backend_rows = [
        {"review": r["review"], "date": r["date"] or None}
        for r in reviews
        if r.get("review")
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(backend_rows, f, ensure_ascii=False, indent=2)
    print(f"Saved backend JSON → {path}  ({len(backend_rows)} records)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scrape airline reviews from Skytrax (airlinequality.com)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--airlines",
        nargs="+",
        choices=list(AIRLINES.keys()),
        default=list(AIRLINES.keys()),
        metavar="SLUG",
        help=(
            "Airline slugs to scrape (space-separated). "
            f"Available: {', '.join(AIRLINES.keys())}. "
            "Default: all."
        ),
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=5,
        metavar="N",
        help="Max pages to scrape per airline (100 reviews/page). Default: 5.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "raw",
        metavar="DIR",
        help="Directory for output files. Default: ./raw",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    print("=" * 60)
    print("Skytrax Airline Review Scraper")
    print(f"  Airlines  : {', '.join(args.airlines)}")
    print(f"  Max pages : {args.max_pages} (~{args.max_pages * 100} reviews/airline)")
    print(f"  Output    : {args.output_dir}")
    print("=" * 60)

    session = requests.Session()
    all_reviews: list[dict] = []

    for slug in args.airlines:
        airline_reviews = scrape_airline(slug, max_pages=args.max_pages, session=session)
        all_reviews.extend(airline_reviews)
        print()

    session.close()

    if not all_reviews:
        print("[error] No reviews collected. Check your internet connection or the site structure.")
        return

    print(f"\n{'=' * 60}")
    print(f"Total reviews collected: {len(all_reviews)}")

    # Breakdown per airline
    from collections import Counter
    counts = Counter(r["airline"] for r in all_reviews)
    for name, n in counts.most_common():
        print(f"  {name}: {n}")

    # Save outputs
    print()
    out = args.output_dir
    _save_csv(all_reviews, out / "reviews.csv")
    _save_json_full(all_reviews, out / "reviews_full.json")
    _save_json_backend(all_reviews, out / "reviews.json")


if __name__ == "__main__":
    main()
