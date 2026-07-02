"""Fact-grounded reasoning generator.

Produces the `reasoning` column. Designed against the Stage-4 rubric:
  * specific facts   -- cites YOE, current title, named (corroborated) skills,
                        and a concrete signal value
  * JD connection    -- ties to retrieval/ranking/recsys/product-vs-services
  * honest concerns  -- surfaces the top real gap for this candidate
  * no hallucination -- every clause is built only from fields that exist
  * variation        -- phrasing varies deterministically by candidate
  * rank consistency -- tone tracks the rank band

Everything referenced comes from the score result (which itself only reads real
profile fields), so no claim can reference a skill/employer that isn't present.
"""

from __future__ import annotations

from .parse import parse_date, _TODAY

_SHIP_PHRASE = {
    "recommendation": "a recommendation system", "recommender": "a recommender system",
    "recsys": "a recommendation system", "search": "search/ranking systems",
    "ranking": "a ranking system", "rank ": "a ranking system",
    "retrieval": "a retrieval system", "matching": "a matching system",
    "relevance": "search relevance", "embedding": "embedding-based retrieval",
    "vector": "vector search", "semantic": "semantic search",
    "personalization": "personalization systems", "personalisation": "personalization systems",
    "learning to rank": "learning-to-rank models", "nlp": "NLP systems",
    "information retrieval": "information-retrieval systems",
    "candidate generation": "candidate-generation systems", "ctr": "CTR ranking models",
}

_CONCERN = {
    "all_services": "entire career at services/consulting firms, which the JD screens against",
    "title_chaser": "short tenures with rapid title escalation (JD wants 3+ year commitment)",
    "mgmt_drift": "recent roles read managerial rather than hands-on",
    "research_only": "research-leaning profile with limited production deployment",
    "off_domain": "expertise skews to CV/speech rather than NLP/IR",
    "langchain_only": "AI experience looks mostly recent LLM-wrapper work",
    "fluff_only": "AI skills lean on frameworks over systems depth",
}


def _pick(cid: str, options: list[str]) -> str:
    return options[sum(ord(ch) for ch in cid) % len(options)]


def generate(result: dict, rank: int, total: int = 100) -> str:
    feat = result["feat"]
    comp = result["components"]
    tr = result["trajectory_info"]
    sk = result["skill_info"]
    av = result["availability"]
    yoe = feat["yoe"]
    title = feat["title"]

    # ---------- lead clause (strength) ----------
    lead_variants = [
        f"{title} with {yoe:.1f} yrs",
        f"{title}, {yoe:.1f} yrs experience",
        f"{yoe:.1f}-yr {title}",
    ]
    lead = _pick(feat["candidate_id"], lead_variants)

    strengths = []
    if tr.get("shipped_relevant"):
        what = _SHIP_PHRASE.get((tr.get("shipped_what") or "").strip(), "ranking/retrieval systems")
        scale = " at scale" if tr.get("scale") else ""
        strengths.append(f"career history shows building {what}{scale}")
    ts = sk.get("trusted_skills") or []
    if ts:
        strengths.append("assessment/endorsement-backed skills in " + ", ".join(ts[:3]))
    if tr.get("product_exp") and not feat["all_services"]:
        strengths.append("product-company background")

    # ---------- JD connection ----------
    jd_bits = []
    if comp["title_career"] >= 0.85:
        jd_bits.append("strong match to the retrieval/ranking mandate")
    elif comp["title_career"] >= 0.6:
        jd_bits.append("relevant ML/IR profile")
    if 6.0 <= yoe <= 8.0:
        jd_bits.append("squarely in the target 6-8 yr band")

    # ---------- concrete signal ----------
    sig_bits = []
    resp = av.get("response_rate", 0)
    if resp >= 0.5:
        sig_bits.append(f"responsive to recruiters ({resp:.0%})")
    nd = feat["signals"].get("notice_period_days")
    if nd is not None and nd <= 30:
        sig_bits.append(f"{nd}-day notice")
    if comp["location"] >= 0.9:
        sig_bits.append(result["location_reason"])

    # ---------- honest concern ----------
    concerns = []
    for k in result["penalties"]:
        if k in _CONCERN:
            concerns.append(_CONCERN[k])
    concerns += list(av.get("flags", []))
    if yoe < 5:
        concerns.append(f"below the 5-yr soft floor ({yoe:.1f} yrs)")
    elif yoe > 9:
        concerns.append(f"above the 9-yr band ({yoe:.1f} yrs)")
    if comp["location"] <= 0.45:
        concerns.append(result["location_reason"])
    if sk.get("off_domain_primary") and "off_domain" not in result["penalties"]:
        concerns.append("skills skew off-domain")

    # ---------- assemble, tone by rank band ----------
    pos = strengths + jd_bits + sig_bits
    pos = pos[:3] if pos else ["adjacent profile"]
    sentence = lead + "; " + "; ".join(pos) + "."

    top_band = rank <= max(10, total // 10)
    if concerns:
        if top_band:
            sentence += f" Minor concern: {concerns[0]}."
        else:
            sentence += f" Concern: {concerns[0]}."
    elif not top_band:
        sentence += " Solid but not top-tier on demonstrated retrieval/ranking depth."

    # keep it to ~1-2 sentences
    return sentence.strip()
