"""Edge-case validation: plain-language fits rise, stuffers & disqualifiers sink."""
import json, sys, time
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from redrob_ranker.parse import stream_candidates, derive
from redrob_ranker.score import score_candidate

DATA = Path(__file__).resolve().parents[1] / "dataset" / "candidates.jsonl"
ADJ = ("data engineer", "analytics engineer", "backend engineer",
       "software engineer", "data analyst")
NONTECH = {"Business Analyst","HR Manager","Accountant","Project Manager","Customer Support",
           "Operations Manager","Content Writer","Sales Executive","Graphic Designer",
           "Marketing Manager","Mechanical Engineer","Civil Engineer"}

rows = []
best_adjacent = []          # adjacent title but shipped a relevant system
worst_stuffers = []         # non-tech + many AI skills
penalty_counter = Counter()
for c in stream_candidates(str(DATA)):
    feat = derive(c); r = score_candidate(feat)
    rows.append((r["score"], r["candidate_id"], feat["title"]))
    for k in r["penalties"]:
        penalty_counter[k] += 1
    tl = feat["title"].lower()
    if any(a in tl for a in ADJ) and r["trajectory_info"]["shipped_relevant"] and r["trajectory_info"]["scale"]:
        best_adjacent.append((r["score"], r["candidate_id"], feat["title"],
                              feat["yoe"], r["components"]["semantic"]))
    from redrob_ranker import config as _cfg
    ai_sk = sum(1 for s in feat["skills"] if s.get("name","").lower() in _cfg.AI_BUZZWORDS)
    if feat["title"] in NONTECH and ai_sk >= 5:
        worst_stuffers.append((r["score"], r["candidate_id"], feat["title"], ai_sk))

rows.sort(key=lambda x: (-x[0], x[1]))
rank = {cid: i+1 for i, (_, cid, _) in enumerate(rows)}

print("=== Best PLAIN-LANGUAGE adjacent fits (adjacent title, shipped+scale) ===")
for sc, cid, title, yoe, sem in sorted(best_adjacent, reverse=True)[:10]:
    print(f"  rank {rank[cid]:5d}  {sc:.3f}  {cid} | {title:22s} yoe={yoe:4.1f} sem={sem:.2f}")
print(f"  (total such candidates: {len(best_adjacent)})")

print(f"\n=== Keyword-stuffers (non-tech title + >=5 AI skills): {len(worst_stuffers)} found ===")
ss = sorted(worst_stuffers, reverse=True)[:8]
for sc, cid, title, n in ss:
    print(f"  BEST-scoring stuffer -> rank {rank[cid]:6d}  {sc:.3f}  {cid} | {title:20s} ({n} AI skills)")
if worst_stuffers:
    best_stuffer_rank = min(rank[cid] for _, cid, _, _ in worst_stuffers)
    print(f"  BEST stuffer rank overall = {best_stuffer_rank} (want: far outside top 100)")

print("\n=== Penalties applied across pool ===")
for k, v in penalty_counter.most_common():
    print(f"  {v:6d}  {k}")
