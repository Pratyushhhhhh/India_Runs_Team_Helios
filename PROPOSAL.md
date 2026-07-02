---
title: "Redrob Intelligent Candidate Ranker — Proposal & Technical Spec"
subtitle: "Intelligent Candidate Discovery & Ranking Challenge"
author: "Team submission"
date: "July 2026"
---

# 1. Executive summary

We built a **hybrid retrieval + rubric re-ranking** system that ranks the top-100
best-fit candidates for the *Senior AI Engineer — Founding Team* job description
out of a 100,000-candidate pool. It runs on CPU, offline, in tens of seconds —
far inside the 5-minute / 16 GB budget.

The central insight is that this challenge does **not** reward a bigger model; it
rewards *faithfully encoding what the JD means* and refusing the traps the
organisers planted. The JD's "read between the lines" and "note to participants"
sections are effectively the grading rubric, so our scorer encodes those stated
preferences and disqualifiers directly, and each of the four traps has a
dedicated counter-measure.

Validated on the full pool, our top-100 contains **zero keyword-stuffers and
zero honeypots**, is composed **entirely of genuine ML/AI/IR roles**, and every
ranking is explained by a fact-grounded, non-templated reason.

# 2. What the challenge actually tests

The composite score is weighted toward the very top of the list:

| Metric | Weight | Measures |
|---|---|---|
| NDCG@10 | 0.50 | quality of the top-10 |
| NDCG@50 | 0.30 | quality of the top-50 |
| MAP | 0.15 | precision across relevance levels |
| P@10 | 0.05 | fraction of top-10 that are relevant |

Because 80% of the score lives in the top-50 (and half in the top-10), precision
at the head of the ranking dominates. The dataset plants four traps, each with a
counter-measure in our design:

- **Keyword-stuffers** — non-technical profiles (e.g. a Marketing Manager) listing many AI skills. Counter: weight *demonstrated work* (titles, role descriptions, trajectory) far above self-listed skills, and never trust a skill at face value.
- **Plain-language Tier-5s** — strong candidates who built a recommendation or search system at a product company but never write "RAG" or "Pinecone." Counter: semantic matching on career-history *text*, not keyword lookup.
- **Honeypots (~80)** — subtly impossible profiles (e.g. an 8-year tenure at a 3-year-old company; "expert" in 10 skills with 0 months used). Counter: high-precision arithmetic consistency checks force them to score 0. Ranking any in the top-10 signals a keyword-only system; >10% in the top-100 is disqualification.
- **Behavioural ghosts** — perfect-on-paper candidates who have not logged in for months and ignore recruiters. Counter: a bounded availability multiplier from the 23 behavioural signals.

# 3. Empirical analysis of the pool

We streamed all 100,000 records to ground the design in the real data rather
than assumptions.

- **Geography:** ~75% India, remainder USA/Australia/Canada/UK/Germany/Singapore/UAE. Target metros (Pune, Noida, Hyderabad, Mumbai, Delhi NCR, Bangalore) are well represented.
- **Title landscape (47 titles):** the pool is dominated by ~5,800-each non-technical roles (Business Analyst, HR Manager, Accountant, …) — the keyword-stuffer reservoir. Genuinely relevant roles are rare: e.g. only 4 "Senior AI Engineer", 3 "Lead AI Engineer", 26 "Recommendation Systems Engineer", 23 "Search Engineer", 14 "NLP Engineer". This matches the JD's statement that it expects few matches.
- **Recall targets:** ~1,047 candidates carry an explicitly relevant title; ~7,730 sit in adjacent titles (Software/Data/Backend/Analytics Engineer) where plain-language Tier-5s hide; ~4,838 non-technical profiles list ≥5 AI skills (the stuffers).
- **Honeypots:** high-precision arithmetic rules flag 57 impossible profiles with no false positives observed; the scorer independently sinks the rest.

These numbers directly set the strategy: recall must reach into the adjacent
pool (not just filter by title), and the re-rank must crush stuffers and
honeypots.

# 4. System architecture

Two phases respect the compute rules: embeddings may be **precomputed offline**
(network/GPU allowed); the **ranking step is CPU-only and offline**.

**Offline (`precompute.py`).** Encode the JD and each candidate's *experience
text* (headline + summary + role titles/descriptions, with titles up-weighted)
into vectors with a local sentence-transformer (BAAI/bge-small-en-v1.5). Cache to
disk. A pure-numpy TF-IDF backend with concept expansion is used automatically if
sentence-transformers is unavailable, so the pipeline runs anywhere.

**Runtime (`rank.py`).**

1. **Semantic recall** — one vectorized cosine between the JD vector and the candidate matrix yields a shortlist (top-K). This is the step that surfaces plain-language fits from adjacent titles.
2. **Rubric re-rank** — a transparent, weighted blend of six components, reduced by JD-disqualifier penalties, then multiplied by a behavioural-availability factor.
3. **Honeypot gate** — impossible profiles are forced to 0.
4. **Output** — top-100 with monotonic scores, deterministic tie-break, and a fact-grounded reason each.

The scoring math:

```
fit   = w_sem·semantic + w_tc·title_career + w_sk·skills
        + w_exp·experience + w_edu·education + w_loc·location
fit'  = max(0, fit − Σ JD_disqualifier_penalties)
score = fit' × availability_multiplier          (∈ [0.55, 1.05])
score = 0                                        if honeypot
```

This deliberately mirrors the hybrid-retrieval-plus-re-ranking system the JD says
it wants the hire to build — which also makes it straightforward to defend in the
Stage-5 interview.

# 5. Scoring components

| Component | Weight | JD basis | How we compute it |
|---|---|---|---|
| Semantic fit | 0.30 | "understand semantic fit beyond keywords" | Cosine of JD vs candidate experience-text embedding. |
| Title & career trajectory | 0.30 | "reason about what the JD means"; disqualifiers | Title-relevance tier + rewards for *shipping* ranking/search/recsys at product companies; penalties for the disqualifiers below. |
| Skill credibility | 0.18 | "skills inventory", anti-stuffing | Each skill earns trust only from proficiency × usage-duration × endorsements × Redrob **assessment score**; a large claim-vs-assessment gap is penalised. |
| Experience band | 0.12 | "what we mean by 5–9 years" | Peaks in the ideal 6–8 band, soft shoulders outside 5–9 (not a hard cut). |
| Education | 0.05 | institution tier / field | Tier + CS/quantitative-field bonus. |
| Location | 0.05 | Pune/Noida preferred, no visa sponsorship | Preferred city > India metro > India-other > out-of-India (relocation/visa friction). |

**JD-disqualifier penalties** (subtracted before the multiplier): entire career
at services/consulting firms; title-chasing (short tenures + rapid title
escalation); management drift (senior engineer who stopped coding); research-only
without production; CV/speech primary without NLP/IR; LangChain-only recency
without pre-LLM ML depth.

**Behavioural-availability multiplier** (bounded [0.55, 1.05]) from the 23
signals: login recency, recruiter response rate, notice period, open-to-work,
interview completion, saves/views, verification. It can gently reward or
meaningfully penalise, but can never turn a weak profile into a top candidate —
fit comes first.

# 6. Anti-trap strategy in detail

- **Keyword-stuffers:** current-title relevance floors non-technical roles at 0.05, and the credibility model discounts skills that lack assessment/duration/endorsement support. Result: the best-scoring stuffer out of 5,238 lands at rank ~1,066.
- **Honeypots:** arithmetic checks (a stint's `duration_months` exceeding its real date span; stated experience far exceeding the career timeline; ≥4 expert/advanced skills with 0 months used) force a 0 score. Result: 0 honeypots in the top-100.
- **Plain-language Tier-5s:** semantic recall over role-description text elevates candidates who "built a recommendation engine at scale" even without the buzzwords; the trajectory parser adds an explicit *shipped-a-relevant-system* reward.
- **Behavioural ghosts:** the availability multiplier down-weights inactive/unresponsive candidates so they don't crowd out reachable ones.

# 7. Reasoning generation (Stage-4)

Each reason is assembled only from fields that exist in the candidate's profile,
so nothing can be hallucinated. It cites specific facts (title, years, trusted
skills, a signal value), connects to a JD requirement, and — for 77% of the
top-100 — surfaces an honest concern. Phrasing varies deterministically per
candidate, and tone tracks the rank band. Validation shows **100/100 distinct
reasonings**, satisfying the variation, specificity, honesty and rank-consistency
checks.

# 8. Compute-constraint compliance

| Constraint | Limit | Our system |
|---|---|---|
| Runtime (ranking) | ≤ 5 min | ~37 s for 100K on a 2-core dev CPU (inline mode); faster with matrix recall |
| Memory | ≤ 16 GB | streams the file; peak well under limit |
| Compute | CPU only | no GPU at rank time |
| Network | off | no API calls; embeddings precomputed offline |
| Disk | ≤ 5 GB | small cached artifacts |

The ranking step is reproducible from a single command; embeddings are the only
precomputed artifact and are produced by a documented offline step.

# 9. Validation results

Measured on the full 100,000-candidate pool (TF-IDF fallback backend):

- Top-10 are Lead/Staff/Senior AI & ML engineers in the 6–8-year band who shipped relevant systems.
- Top-100 are **entirely genuine ML/AI/IR roles**.
- **0 keyword-stuffers** in the top-100 (best stuffer ≈ rank 1,066).
- **0 honeypots** in the top-100 (disqualification is >10%).
- Scores strictly non-increasing, 0.8939 → 0.6694 (well differentiated).
- **100/100 distinct reasonings.**
- Official `validate_submission.py`: **"Submission is valid."**

# 10. Production roadmap

- **Scale to 200K+ / many JDs:** persist the embedding matrix and replace brute-force cosine with an ANN index (FAISS/HNSW); the rubric re-rank then runs only over a few-thousand-candidate shortlist.
- **Learning-to-rank:** once click/response ground truth exists, train a LightGBM ranker on the current transparent features to auto-tune weights — while keeping the explainable scorer as a fallback and sanity check.
- **LLM re-ranking:** for the final top-N only (never the full pool), an offline LLM pass could refine ordering and reasoning, staying within a latency budget.
- **Evaluation harness:** NDCG@10/@50, MAP, P@10 with offline-to-online correlation tracking, exactly as the JD requires of the hire.

# 11. Interview talking points

The architecture is intentionally the one the JD is hiring for: hybrid dense
retrieval, a transparent ranking layer, explicit evaluation, and clear
latency-quality tradeoffs. Every ranking decision is inspectable and defensible;
there are no black-box steps and no per-candidate LLM calls.

# 12. AI-tool transparency

AI assistance (Claude) was used for architecture discussion, empirical data
analysis, code review and drafting. All ranking logic is hand-designed and
grounded in the JD rubric; no candidate data is sent to any LLM, and the ranking
step makes no network calls.

# Appendix: reproduce

```bash
pip install -r requirements.txt
python precompute.py --candidates dataset/candidates.jsonl \
    --artifacts artifacts --backend auto --save-matrix      # offline
python rank.py --candidates dataset/candidates.jsonl --out submission.csv  # CPU, offline
python dataset/validate_submission.py submission.csv
```
