"""Validate the rubric scorer on the full 100K pool (proxy semantic, no embeddings yet).

Checks:
  * honeypots are forced out of the top ranks
  * keyword-stuffers (non-tech title + many AI skills) do NOT reach the top
  * genuine ML/IR fits and 'shipped a relevant system' profiles rise
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from redrob_ranker.parse import stream_candidates, derive
from redrob_ranker.score import score_candidate
from redrob_ranker import config

DATA = Path(__file__).resolve().parents[1] / "dataset" / "candidates.jsonl"
HONEYPOTS = set(json.load(open(Path(__file__).resolve().parents[1] / "honeypot_ids.json")))

NONTECH = {"Business Analyst", "HR Manager", "Accountant", "Project Manager",
           "Customer Support", "Operations Manager", "Content Writer",
           "Sales Executive", "Graphic Designer", "Marketing Manager",
           "Mechanical Engineer", "Civil Engineer"}

t = time.time()
results = []
n = 0
hp_scored = []
for c in stream_candidates(str(DATA)):
    n += 1
    feat = derive(c)
    r = score_candidate(feat)
    results.append((r["score"], r["candidate_id"], feat["title"], feat["yoe"],
                    r["components"], r["honeypot"], r["trajectory_info"]["shipped_relevant"]))
    if c["candidate_id"] in HONEYPOTS:
        hp_scored.append(r["score"])

results.sort(key=lambda x: (-x[0], x[1]))
elapsed = time.time() - t
print(f"scored {n} candidates in {elapsed:.1f}s  ({n/elapsed:.0f}/s)\n")

top100 = results[:100]
print("=== TOP 20 ===")
for i, (sc, cid, title, yoe, comp, hp, ship) in enumerate(top100[:20], 1):
    print(f"{i:2d}. {sc:.3f} {cid} | {title:32s} yoe={yoe:4.1f} "
          f"sem={comp['semantic']:.2f} tc={comp['title_career']:.2f} "
          f"sk={comp['skills']:.2f} {'SHIP' if ship else ''}")

# honeypot audit
hp_in_top100 = [cid for _, cid, *_ in top100 if cid in HONEYPOTS]
print(f"\nHoneypots in top 100: {len(hp_in_top100)}  (must be 0; DQ if >10)")
print(f"Honeypot scores (all should be 0): max={max(hp_scored) if hp_scored else 'n/a'}")

# stuffer audit
stuffer_titles_in_top = [t for _, _, t, *_ in top100 if t in NONTECH]
print(f"Non-tech titles in top 100: {len(stuffer_titles_in_top)}  -> {set(stuffer_titles_in_top)}")

# title mix of top 100
from collections import Counter
print("\nTitle mix of top 100:")
for tl, ct in Counter(t for _, _, t, *_ in top100).most_common():
    print(f"  {ct:3d}  {tl}")

# how many top-100 shipped a relevant system
print(f"\nTop-100 who 'shipped a relevant system': "
      f"{sum(1 for *_, ship in top100 if ship)}")
