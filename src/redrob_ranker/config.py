"""JD knowledge base for the 'Senior AI Engineer - Founding Team' role.

Everything the job description says it *wants*, *would like*, *does NOT want*,
and *disqualifies* is encoded here as data so the scorer stays transparent and
tunable. Line references below point at job_description.docx.

Design principle from the JD's note to participants:
    "The right answer involves reasoning about the gap between what the JD says
     and what the JD means."  So we score demonstrated work (titles + role
     descriptions + trajectory) far above self-listed skills.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# TITLE RELEVANCE
# Current/most-recent title is the single strongest anti-keyword-stuffer signal.
# Tiers are matched by substring (lower-cased). Order matters: first hit wins.
# ---------------------------------------------------------------------------
TITLE_TIERS: list[tuple[float, tuple[str, ...]]] = [
    # exact / near-exact fit for the role
    (1.00, ("senior ai engineer", "lead ai engineer", "staff machine learning",
            "senior machine learning", "senior applied scientist", "applied scientist")),
    # strong ML/AI/IR engineering fit
    (0.90, ("machine learning engineer", "ml engineer", "applied ml", "ai engineer",
            "recommendation systems", "search engineer", "nlp engineer",
            "senior software engineer (ml)", "software engineer (ml)")),
    # relevant but needs corroboration (research tilt / seniority / specialisation)
    (0.72, ("data scientist", "senior data scientist", "ai research", "ai specialist")),
    # adjacent: often where "plain-language Tier-5s" hide (product SWE / data infra)
    (0.55, ("senior data engineer", "data engineer", "analytics engineer",
            "backend engineer", "senior software engineer", "software engineer")),
    # weak-adjacent engineering
    (0.35, ("full stack", "cloud engineer", "devops", "data analyst",
            "java developer", ".net developer", "mobile developer",
            "frontend engineer", "qa engineer")),
]
# Everything else (Marketing Manager, HR Manager, Accountant, ...) => 0.05.
# A candidate whose CURRENT title is non-technical is almost never a fit no
# matter how many AI skills they list -- this is the keyword-stuffer trap.
NONTECH_TITLE_FLOOR = 0.05

# Titles that are relevant on paper but the JD explicitly warns about.
RESEARCH_TILT_TITLES = ("ai research", "research engineer", "research scientist",
                        "applied scientist")
CV_SPEECH_TITLES = ("computer vision", "vision engineer", "speech", "robotics")

# ---------------------------------------------------------------------------
# SKILLS  (JD "skills inventory")
# We grade *what the skill implies*, not raw keyword presence, and we only trust
# a skill after credibility.py corroborates it (endorsements/assessment/duration).
# ---------------------------------------------------------------------------
SKILLS_CORE = {  # "Things you absolutely need"
    "embeddings", "sentence-transformers", "bge", "e5", "vector search",
    "semantic search", "information retrieval", "retrieval", "ranking",
    "learning to rank", "recommendation systems", "recsys", "rag",
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "bm25", "hybrid search", "nearest neighbor", "ann",
}
SKILLS_ML_FOUNDATION = {
    "machine learning", "deep learning", "nlp", "natural language processing",
    "pytorch", "tensorflow", "transformers", "neural networks",
    "xgboost", "lightgbm", "scikit-learn", "feature engineering", "mlops",
    "model deployment", "python",
}
SKILLS_NICE = {  # "Things we'd like you to have but won't reject you for"
    "fine-tuning llms", "lora", "qlora", "peft", "llm fine-tuning",
    "distributed systems", "inference optimization", "a/b testing",
    "ndcg", "mrr", "evaluation",
}
# Skills that, when they are the candidate's *primary* expertise, are a negative
# signal (JD: CV/speech/robotics without NLP/IR "you'd be re-learning fundamentals").
SKILLS_OFF_DOMAIN = {
    "image classification", "computer vision", "object detection",
    "speech recognition", "asr", "robotics", "reinforcement learning",
}
# "Framework enthusiast" fluff -- fine to have, but not what the JD needs.
SKILLS_FRAMEWORK_FLUFF = {"langchain", "llamaindex", "autogpt"}

# Skills used for keyword-stuffer detection (AI-flavoured buzzwords).
AI_BUZZWORDS = (SKILLS_CORE | SKILLS_ML_FOUNDATION | SKILLS_OFF_DOMAIN |
                {"llm", "llms", "generative ai", "gen ai", "prompt engineering"})

# ---------------------------------------------------------------------------
# COMPANIES
# JD: reject candidates whose *entire* career is at services/consulting firms.
# (Being currently at one but with prior product experience is fine.)
# ---------------------------------------------------------------------------
SERVICES_COMPANIES = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "hcltech", "tech mahindra", "mindtree", "ltimindtree",
    "ltimindtree", "mphasis", "mphasis", "birlasoft", "hexaware", "l&t infotech",
    "dxc", "ibm services", "deloitte", "kpmg", "pwc", "ey", "genpact",
}
# Obvious product/tech companies (synthetic dataset uses placeholders too, e.g.
# Hooli, Initech, Globex) -- treated as non-services / product by default.
KNOWN_PRODUCT = {
    "google", "meta", "amazon", "microsoft", "netflix", "flipkart", "swiggy",
    "zomato", "uber", "ola", "phonepe", "razorpay", "cred", "meesho",
    "hooli", "initech", "globex", "stark industries", "wayne enterprises",
    "pied piper", "aviato", "dunder mifflin", "acme corp",
}

# ---------------------------------------------------------------------------
# LOCATION  (JD: Pune/Noida preferred; Hyderabad/Mumbai/Delhi NCR/Bangalore OK;
#            outside India case-by-case, no visa sponsorship.)
# ---------------------------------------------------------------------------
PREFERRED_CITIES = ("pune", "noida")
ACCEPTABLE_CITIES = ("hyderabad", "mumbai", "delhi", "new delhi", "gurgaon",
                     "gurugram", "ncr", "bangalore", "bengaluru", "navi mumbai")

# ---------------------------------------------------------------------------
# EXPERIENCE  (JD "what we mean by 5-9 years": range not a hard rule; ideal 6-8)
# ---------------------------------------------------------------------------
YOE_IDEAL_LOW, YOE_IDEAL_HIGH = 6.0, 8.0
YOE_SOFT_LOW, YOE_SOFT_HIGH = 5.0, 9.0

# ---------------------------------------------------------------------------
# COMPONENT WEIGHTS  (sum ~= 1.0 for the additive "fit" core; behavioural
# availability is applied as a MULTIPLIER, not added -- see score.py)
# ---------------------------------------------------------------------------
WEIGHTS = {
    "semantic": 0.30,     # embedding similarity: JD <-> candidate experience text
    "title_career": 0.30, # current + past titles, trajectory quality
    "skills": 0.18,       # credibility-weighted skill match
    "experience": 0.12,   # years-of-experience band
    "education": 0.05,    # institution tier / field
    "location": 0.05,     # geography fit
}

# Behavioural availability multiplier bounds (score.py). A perfect-on-paper
# ghost gets scaled down; it can never inflate a weak profile above its ceiling.
AVAIL_MULT_MIN, AVAIL_MULT_MAX = 0.55, 1.05

# Penalties (subtracted from fit before the availability multiplier).
PENALTY_ALL_SERVICES = 0.25      # entire career at services firms
PENALTY_TITLE_CHASER = 0.12      # job-hop + title escalation
PENALTY_MGMT_DRIFT = 0.15        # senior who stopped coding
PENALTY_RESEARCH_ONLY = 0.20     # pure research, no production
PENALTY_OFF_DOMAIN = 0.15        # CV/speech/robotics without NLP/IR
PENALTY_LANGCHAIN_ONLY = 0.15    # only recent LLM-wrapper experience

TODAY = "2026-07-02"  # reference date for recency / tenure math

# ---------------------------------------------------------------------------
# JD QUERY TEXT -- distilled from job_description.docx into the signal-bearing
# requirements, used as the query vector for semantic matching (both backends).
# ---------------------------------------------------------------------------
JD_QUERY_TEXT = (
    "Senior AI Engineer for the founding team of an AI-native talent intelligence "
    "platform. Owns the intelligence layer: ranking, retrieval, and matching "
    "systems that decide what recruiters and candidates see. "
    "Production experience with embeddings-based retrieval systems "
    "(sentence-transformers, BGE, E5, OpenAI embeddings) deployed to real users, "
    "handling embedding drift, index refresh, retrieval-quality regression. "
    "Production experience with vector databases and hybrid search infrastructure "
    "(Pinecone, Weaviate, Qdrant, Milvus, FAISS, OpenSearch, Elasticsearch, BM25). "
    "Built and shipped end-to-end ranking, search, or recommendation systems at "
    "meaningful scale at product companies, not services or research. "
    "Strong Python and code quality. Hybrid dense retrieval, learning-to-rank, "
    "LLM-based re-ranking, fine-tuning. Designs evaluation frameworks for ranking "
    "systems: NDCG, MRR, MAP, offline-to-online correlation, A/B testing. "
    "Six to eight years total experience with four to five in applied ML at "
    "product companies. Ships fast, product-minded, based in or willing to "
    "relocate to Pune or Noida."
)


# ---------------------------------------------------------------------------
# JD QUERY TEXT  -- distilled from job_description.docx into the signal-bearing
# requirements, used as the query vector for semantic matching (both backends).
# ---------------------------------------------------------------------------
JD_QUERY_TEXT = (
    "Senior AI Engineer for the founding team of an AI-native talent intelligence "
    "platform. Owns the intelligence layer: ranking, retrieval, and matching "
    "systems that decide what recruiters and candidates see. "
    "Production experience with embeddings-based retrieval systems "
    "(sentence-transformers, BGE, E5, OpenAI embeddings) deployed to real users, "
    "handling embedding drift, index refresh, retrieval-quality regression. "
    "Production experience with vector databases and hybrid search infrastructure "
    "(Pinecone, Weaviate, Qdrant, Milvus, FAISS, OpenSearch, Elasticsearch, BM25). "
    "Built and shipped end-to-end ranking, search, or recommendation systems at "
    "meaningful scale at product companies, not services or research. "
    "Strong Python and code quality. Hybrid dense retrieval, learning-to-rank, "
    "LLM-based re-ranking, fine-tuning. Designs evaluation frameworks for ranking "
    "systems: NDCG, MRR, MAP, offline-to-online correlation, A/B testing. "
    "Six to eight years total experience with four to five in applied ML at "
    "product companies. Ships fast, product-minded, based in or willing to "
    "relocate to Pune or Noida."
)
