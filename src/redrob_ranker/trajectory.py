"""Career-trajectory analysis.

The JD's "things we explicitly do NOT want" section is the richest source of
ranking signal, and none of it is visible from the skills list -- it lives in
the *shape* of the career and the free-text role descriptions. We read that
shape here.

Rewards (what the JD's 'read between the lines' section calls a real fit):
    shipped_relevant : built/shipped a ranking, search, recommendation, retrieval
                       or matching system -- even if the words 'RAG'/'Pinecone'
                       never appear. This is the plain-language Tier-5 signal.
    product_exp      : worked at product companies, not only services firms.

Penalties (JD disqualifiers):
    all_services     : entire career at TCS/Infosys/Wipro/... type firms.
    title_chaser     : short average tenure + Senior->Staff->Principal escalation.
    mgmt_drift       : senior IC who moved into pure management/architecture and
                       stopped writing production code.
    research_only    : research/academic roles with no production deployment.
    langchain_only   : only recent (<~1yr) LLM-wrapper work, no pre-LLM ML depth.
"""

from __future__ import annotations

from . import config

_SHIP = ("built", "shipped", "deployed", "designed", "launched", "developed",
         "implemented", "owned", "led the", "productionis", "productioniz")
_RELEVANT_SYS = ("recommendation", "recommender", "search", "ranking", "rank ",
                 "retrieval", "recsys", "matching", "relevance", "embedding",
                 "vector", "semantic", "nlp", "information retrieval",
                 "personalization", "personalisation", "recommendation system",
                 "search engine", "learning to rank", "ctr", "candidate generation")
_SCALE = ("scale", "production", "real users", "million", "latency", "throughput",
          "qps", "p99", "billions", "high-traffic", "low-latency")
_MGMT = ("managed", "management", "stakeholder", "roadmap", "headcount",
         "people manager", "team of", "hiring", "mentored", "directed",
         "strategy", "budget")
_CODE = ("python", "code", "built", "implemented", "designed", "deployed",
         "pipeline", "model", "api", "system", "algorithm", "wrote")
_RESEARCH_ORG = ("university", "institute", "iit ", "iisc", "lab", "research center",
                 "research centre", "academia", ".edu")
_LLM_WRAPPER = ("langchain", "llamaindex", "openai api", "gpt-4", "chatgpt",
                "prompt", "autogpt")


def _text_of(hist_item: dict) -> str:
    return f"{hist_item.get('title','')} {hist_item.get('description','')}".lower()


def trajectory_signals(feat: dict) -> dict:
    hist = feat["hist"]
    joined = " ".join(_text_of(h) for h in hist)

    # ---- positive: shipped a relevant system -----------------------------
    shipped_relevant = False
    shipped_what = None
    for h in hist:
        t = _text_of(h)
        if any(v in t for v in _SHIP) and any(r in t for r in _RELEVANT_SYS):
            shipped_relevant = True
            shipped_what = next((r for r in _RELEVANT_SYS if r in t), None)
            break
    scale = any(w in joined for w in _SCALE)
    product_exp = feat["n_roles"] > feat["n_services"]  # >=1 non-services role

    traj = 0.0
    if shipped_relevant:
        traj += 0.55
    if any(r in joined for r in _RELEVANT_SYS):
        traj += 0.15
    if scale:
        traj += 0.12
    if product_exp:
        traj += 0.10
    # healthy tenure (not a hopper, not stagnant)
    if 18 <= feat["avg_tenure_months"] <= 72:
        traj += 0.08
    traj = min(1.0, traj)

    # ---- penalties -------------------------------------------------------
    penalties: dict[str, float] = {}
    flags: list[str] = []

    if feat["all_services"]:
        penalties["all_services"] = config.PENALTY_ALL_SERVICES
        flags.append("entire career at services/consulting firms")

    # title-chaser: >=4 roles, short avg tenure, and title escalation present
    titles_l = [h.get("title", "").lower() for h in hist]
    escalation = sum(any(k in t for k in ("senior", "staff", "principal", "lead"))
                     for t in titles_l)
    if feat["n_roles"] >= 4 and feat["avg_tenure_months"] < 20 and escalation >= 2:
        penalties["title_chaser"] = config.PENALTY_TITLE_CHASER
        flags.append("job-hopping with rapid title escalation")

    # management drift: current/most-recent role is managerial with little
    # hands-on signal, and the person is senior enough for it to matter.
    recent = _text_of(hist[0]) if hist else ""
    mgmt_hits = sum(w in recent for w in _MGMT)
    code_hits = sum(w in recent for w in _CODE)
    # Only meaningful for candidates on a technical track (the JD's concern is a
    # senior *engineer* who stopped coding -- not a career non-technical manager,
    # who is already filtered out by title relevance).
    if feat["title_tier"] >= 0.5 and feat["yoe"] >= 8 and mgmt_hits >= 2 and code_hits <= 1:
        penalties["mgmt_drift"] = config.PENALTY_MGMT_DRIFT
        flags.append("recent roles look managerial, not hands-on")

    # research-only: research title + academic org + no production words
    tl = feat["title"].lower()
    research_title = any(k in tl for k in config.RESEARCH_TILT_TITLES)
    academic = any(o in joined for o in _RESEARCH_ORG)
    if research_title and academic and not any(w in joined for w in _SCALE):
        penalties["research_only"] = config.PENALTY_RESEARCH_ONLY
        flags.append("research/academic profile without production deployment")

    # langchain-only recency: LLM-wrapper work but no pre-LLM ML depth
    skill_names = {s.get("name", "").lower() for s in feat["skills"]}
    has_wrapper = bool(skill_names & config.SKILLS_FRAMEWORK_FLUFF) or \
        any(w in joined for w in _LLM_WRAPPER)
    pre_llm_ml = any(
        (s.get("name", "").lower() in config.SKILLS_ML_FOUNDATION
         and (s.get("duration_months", 0) or 0) >= 24)
        for s in feat["skills"]
    )
    if has_wrapper and not pre_llm_ml and feat["yoe"] < 6:
        penalties["langchain_only"] = config.PENALTY_LANGCHAIN_ONLY
        flags.append("mainly recent LLM-wrapper work, limited pre-LLM ML depth")

    return {
        "trajectory_score": traj,
        "shipped_relevant": shipped_relevant,
        "shipped_what": shipped_what,
        "scale": scale,
        "product_exp": product_exp,
        "penalties": penalties,
        "penalty_total": sum(penalties.values()),
        "flags": flags,
    }
