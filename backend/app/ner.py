"""Named Entity Recognition module using spaCy en_core_web_sm."""
from __future__ import annotations

import subprocess
import sys
from collections import Counter

_nlp = None


def initialize_ner() -> None:
    """Load spaCy model once. Auto-downloads en_core_web_sm if missing."""
    global _nlp
    if _nlp is not None:
        return
    try:
        import spacy

        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            subprocess.run(
                [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
                check=True,
                capture_output=True,
            )
            _nlp = spacy.load("en_core_web_sm")
        print("spaCy NER model loaded ✓")
    except Exception as exc:
        print(f"[NER] spaCy unavailable: {exc}")
        _nlp = None


# Entity labels that are useful for airline-review context
_USEFUL_LABELS = {"ORG", "GPE", "FAC", "LOC", "PERSON", "PRODUCT", "NORP", "EVENT"}

_LABEL_DESCRIPTIONS: dict[str, str] = {
    "PERSON": "People",
    "NORP": "Nationalities / groups",
    "FAC": "Facilities (airports, terminals)",
    "ORG": "Organisations / airlines",
    "GPE": "Countries, cities, states",
    "LOC": "Locations",
    "PRODUCT": "Products / aircraft",
    "EVENT": "Named events",
    "WORK_OF_ART": "Titles",
    "LAW": "Legal documents",
    "LANGUAGE": "Languages",
    "DATE": "Dates",
    "TIME": "Times",
    "PERCENT": "Percentages",
    "MONEY": "Monetary values",
    "QUANTITY": "Measurements",
    "ORDINAL": "Ordinal numbers",
    "CARDINAL": "Cardinal numbers",
}


def _label_desc(label: str) -> str:
    return _LABEL_DESCRIPTIONS.get(label, label)


def extract_entities(text: str) -> list[dict]:
    """Extract named entities from a single text string."""
    if _nlp is None:
        return []
    doc = _nlp((text or "").strip()[:5000])
    seen: set[tuple[str, str]] = set()
    entities: list[dict] = []
    for ent in doc.ents:
        key = (ent.text.strip(), ent.label_)
        if key in seen or not ent.text.strip():
            continue
        seen.add(key)
        entities.append(
            {
                "text": ent.text.strip(),
                "label": ent.label_,
                "description": _label_desc(ent.label_),
            }
        )
    return entities


def ner_summary(texts: list[str], top_k: int = 20) -> dict:
    """
    Run NER over up to 500 texts and return:
    - entities_by_type: {LABEL: {description, top: [{text, count}]}}
    - top_entities: flat ranked list [{text, count, label}]
    """
    if _nlp is None:
        return {"available": False, "reviews_processed": 0, "entities_by_type": {}, "top_entities": []}

    type_counter: dict[str, Counter[str]] = {}
    label_for_text: dict[str, str] = {}

    for text in texts[:500]:
        if not text or not text.strip():
            continue
        for ent in extract_entities(text):
            lbl = ent["label"]
            if lbl not in _USEFUL_LABELS:
                continue
            if lbl not in type_counter:
                type_counter[lbl] = Counter()
            type_counter[lbl][ent["text"]] += 1
            label_for_text.setdefault(ent["text"], lbl)

    entities_by_type = {
        lbl: {
            "description": _label_desc(lbl),
            "top": [{"text": t, "count": c} for t, c in counter.most_common(top_k)],
        }
        for lbl, counter in sorted(type_counter.items())
    }

    # Flat top list with labels for display
    all_counter: Counter[str] = Counter()
    for counter in type_counter.values():
        all_counter.update(counter)

    top_entities = [
        {"text": t, "count": c, "label": label_for_text.get(t, "")}
        for t, c in all_counter.most_common(top_k)
    ]

    return {
        "available": True,
        "reviews_processed": min(len(texts), 500),
        "entities_by_type": entities_by_type,
        "top_entities": top_entities,
    }
