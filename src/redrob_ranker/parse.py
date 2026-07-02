"""Candidate loading + derived fields.

The dataset is 100K JSONL records (~465 MB). We *stream* it (never hold all
parsed dicts in RAM) and compute a compact feature dict per candidate.
"""

from __future__ import annotations

import gzip
import json
from datetime import date
from typing import Iterator

from . import config


def _open(path: str):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def stream_candidates(path: str) -> Iterator[dict]:
    """Yield one candidate dict per line. Handles .jsonl and .jsonl.gz."""
    with _open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        y, m, d = map(int, s[:10].split("-"))
        return date(y, m, d)
    except Exception:
        return None


def months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


_TODAY = parse_date(config.TODAY)


def title_tier(title: str) -> float:
    """Map a job title to a relevance weight in [0.05, 1.0]."""
    tl = (title or "").lower()
    for score, needles in config.TITLE_TIERS:
        if any(n in tl for n in needles):
            return score
    return config.NONTECH_TITLE_FLOOR


def is_services(company: str) -> bool:
    cl = (company or "").lower()
    return any(s in cl for s in config.SERVICES_COMPANIES)


def experience_text(c: dict) -> str:
    """Concatenate the free-text fields that describe what a candidate has
    actually *done* -- used for embedding-based semantic matching. Titles and
    role descriptions are weighted by repetition (they matter most)."""
    p = c.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", "")]
    for h in c.get("career_history", []):
        # repeat the title so it carries weight in the embedding
        parts.append(f"{h.get('title','')}. {h.get('title','')}. {h.get('description','')}")
    return "  ".join(x for x in parts if x)


def derive(c: dict) -> dict:
    """Compute a compact, scorer-ready feature dict for one candidate."""
    p = c.get("profile", {})
    hist = c.get("career_history", [])
    skills = c.get("skills", [])
    sig = c.get("redrob_signals", {})

    starts = [parse_date(h.get("start_date")) for h in hist]
    starts = [s for s in starts if s]
    ends = [parse_date(h.get("end_date")) or (_TODAY if h.get("is_current") else None)
            for h in hist]
    ends = [e for e in ends if e]
    span_months = months_between(min(starts), max(ends)) if starts and ends else 0

    companies = [h.get("company", "") for h in hist]
    n_services = sum(1 for c_ in companies if is_services(c_))
    all_services = bool(companies) and n_services == len(companies)

    # average tenure per role (title-chaser signal)
    durations = [(h.get("duration_months", 0) or 0) for h in hist]
    avg_tenure = (sum(durations) / len(durations)) if durations else 0

    return {
        "candidate_id": c["candidate_id"],
        "raw": c,
        "title": p.get("current_title", ""),
        "title_tier": title_tier(p.get("current_title", "")),
        "yoe": float(p.get("years_of_experience", 0) or 0),
        "location": p.get("location", ""),
        "country": p.get("country", ""),
        "company": p.get("current_company", ""),
        "hist": hist,
        "skills": skills,
        "signals": sig,
        "span_months": span_months,
        "durations": durations,
        "avg_tenure_months": avg_tenure,
        "n_roles": len(hist),
        "n_services": n_services,
        "all_services": all_services,
        "exp_text": experience_text(c),
    }
