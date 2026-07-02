"""Redrob intelligent candidate ranker.

A hybrid retrieval + rubric re-ranking system for the Redrob
"Intelligent Candidate Discovery & Ranking" challenge.

Pipeline (see rank.py):
    1. offline: embed JD + candidate "experience text"  (precompute.py)
    2. recall:  vectorized semantic similarity  -> candidate shortlist
    3. rerank:  transparent, JD-grounded feature scorer  (score.py)
    4. output:  top-100 CSV with fact-grounded reasoning (reason.py)

The scorer is deliberately transparent (no black-box) so every rank can be
defended in the Stage-5 interview and explained in the reasoning column.
"""

__version__ = "0.1.0"
