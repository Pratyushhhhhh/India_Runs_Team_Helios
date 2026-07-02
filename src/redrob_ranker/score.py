"""Composite scoring: blend components -> penalise -> availability -> honeypot gate.

    fit   = w_sem*semantic + w_tc*title_career + w_sk*skills
            + w_exp*experience + w_edu*education + w_loc*location
    fit'  = max(0, fit - penalties)                     # JD disqualifiers
    score = fit' * availability_multiplier              # behavioural modifier
    score = 0                if honeypot                # impossibility gate

Everything is transparent and bounded so any rank is explainable and defensible.
"""

from __future__ import annotations

import math

from . import config
from .credibility import skill_signals
from .trajectory import trajectory_signals
from .signals import availability
from .honeypot import honeypot_flags

# Term bag for the text-overlap semantic *fallback* (real ranker uses embeddings)
_JD_TERMS = sorted(config.SKILLS_CORE | config.SKILLS_ML_FOUNDATION | {
    "recommendation", "search", "ranking", "retrieval", "relevance", "matching",
    "recsys", "personalization", "semantic", "vector", "embedding", "nlp",
    "production", "scale", "latency", "evaluation", "ndcg",
})


def _proxy_semantic(exp_text: str) -> float:
    t = exp_text.lower()
    hits = sum(1 for term in _JD_TERMS if term in t)
    return 1.0 - math.exp(-hits / 4.0)   # saturating


def experience_score(yoe: float) -> float:
    """Peak in the ideal 6-8 band, gentle shoulders, soft outside 5-9."""
    lo, hi = config.YOE_IDEAL_LOW, config.YOE_IDEAL_HIGH
    if lo <= yoe <= hi:
        return 1.0
    if yoe < lo:
        # 5->~0.85, 3->~0.5, 0->~0.15
        return max(0.15, 1.0 - (lo - yoe) * 0.17)
    # above ideal: 9->~0.9, 12->~0.65, 16+->~0.4
    return max(0.4, 1.0 - (yoe - hi) * 0.075)


def location_score(feat: dict) -> tuple[float, str]:
    loc = feat["location"].lower()
    country = feat["country"].lower()
    relocate = bool(feat["signals"].get("willing_to_relocate"))
    if any(c in loc for c in config.PREFERRED_CITIES):
        return 1.0, "in a preferred city (Pune/Noida)"
    if any(c in loc for c in config.ACCEPTABLE_CITIES):
        return 0.9, "in an acceptable metro (Hyderabad/Mumbai/Delhi/Bangalore)"
    if country == "india":
        return (0.7, "India-based, willing to relocate") if relocate else \
               (0.55, "India-based, relocation unclear")
    # outside India: visa friction, JD does not sponsor
    return (0.45, "outside India but willing to relocate") if relocate else \
           (0.2, "outside India, no relocation (visa friction)")


def education_score(feat: dict) -> float:
    edu = feat["raw"].get("education", [])
    if not edu:
        return 0.5
    tier_map = {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.62,
                "tier_4": 0.45, "unknown": 0.5}
    best = max(tier_map.get(e.get("tier", "unknown"), 0.5) for e in edu)
    fields = " ".join(e.get("field_of_study", "").lower() for e in edu)
    if any(k in fields for k in ("computer", "software", "data", "statistic",
                                 "math", "electr", "information")):
        best = min(1.0, best + 0.08)
    return best


def score_candidate(feat: dict, semantic: float | None = None) -> dict:
    """Score one candidate. `semantic` in [0,1] from embeddings; if None a
    text-overlap proxy is used so the scorer runs standalone."""
    hp = honeypot_flags(feat)

    sem = semantic if semantic is not None else _proxy_semantic(feat["exp_text"])
    sk = skill_signals(feat)
    tr = trajectory_signals(feat)
    av = availability(feat)
    exp = experience_score(feat["yoe"])
    loc, loc_reason = location_score(feat)
    edu = education_score(feat)

    title_career = 0.5 * feat["title_tier"] + 0.5 * tr["trajectory_score"]

    w = config.WEIGHTS
    fit = (w["semantic"] * sem +
           w["title_career"] * title_career +
           w["skills"] * sk["skill_score"] +
           w["experience"] * exp +
           w["education"] * edu +
           w["location"] * loc)

    penalties = dict(tr["penalties"])
    if sk["off_domain_primary"]:
        penalties["off_domain"] = config.PENALTY_OFF_DOMAIN
    if sk["fluff_only"]:
        penalties["fluff_only"] = 0.06
    penalty_total = sum(penalties.values())

    fit_adj = max(0.0, fit - penalty_total)
    score = fit_adj * av["multiplier"]

    if hp:
        score = 0.0

    return {
        "candidate_id": feat["candidate_id"],
        "score": score,
        "fit": fit,
        "fit_adj": fit_adj,
        "honeypot": hp,
        "components": {
            "semantic": sem, "title_career": title_career,
            "title_tier": feat["title_tier"], "trajectory": tr["trajectory_score"],
            "skills": sk["skill_score"], "experience": exp,
            "education": edu, "location": loc,
        },
        "penalties": penalties,
        "availability": av,
        "skill_info": sk,
        "trajectory_info": tr,
        "location_reason": loc_reason,
        "feat": feat,
    }
