"""End-to-end ranker: recall (semantic) -> re-rank (rubric) -> top-100 CSV.

Runtime step: CPU-only, no network. Two recall modes, chosen by the artifacts:
  matrix mode  (embeddings.npy present, e.g. sentence-transformers precompute):
      one vectorized cosine M @ q -> top-K shortlist -> rubric re-rank.
  inline mode  (tfidf, no matrix): a cheap relevance prefilter selects the
      recall set, then each is embedded on the fly and rubric-scored. Ideal for
      a single JD and avoids persisting a large matrix.

    python rank.py --candidates dataset/candidates.jsonl \
        --artifacts artifacts --out submission.csv
"""
from __future__ import annotations
import argparse, csv, json, os, time
import numpy as np
from .parse import stream_candidates, derive, title_tier, experience_text
from .score import score_candidate
from .reason import generate
from .embed import TfidfBackend, tokenize
from . import config

# terms that make an adjacent-title candidate worth full scoring (plain-language fits)
_RECALL_TERMS = tuple(sorted(config.SKILLS_CORE | {
    "recommendation", "recommender", "search", "ranking", "retrieval", "relevance",
    "matching", "recsys", "personalization", "semantic", "embedding", "vector",
    "nlp", "information retrieval", "learning to rank",
}))


def _qn(q):
    return q / (np.linalg.norm(q) + 1e-9)


def rank(candidates, artifacts, out, recall_k=5000, keep=100):
    t0 = time.time()
    meta = json.load(open(os.path.join(artifacts, "meta.json")))
    q = np.load(os.path.join(artifacts, "jd_vec.npy"))
    qn = _qn(q)
    has_matrix = meta.get("has_matrix") and os.path.exists(os.path.join(artifacts, "embeddings.npy"))

    id2sim, recall_ids, backend = {}, None, None
    if has_matrix:
        ids = json.load(open(os.path.join(artifacts, "ids.json")))
        M = np.load(os.path.join(artifacts, "embeddings.npy"), mmap_mode="r")
        sims = np.empty(M.shape[0], dtype=np.float32)
        for s in range(0, M.shape[0], 20000):
            e = min(s + 20000, M.shape[0])
            sims[s:e] = np.asarray(M[s:e]) @ qn
        lo, hi = float(sims.min()), float(sims.max()); span = (hi - lo) or 1.0
        id2sim = {ids[i]: float((sims[i] - lo) / span) for i in range(len(ids))}
        order = np.argsort(-sims)
        recall_ids = {ids[i] for i in order[:recall_k]}
        print(f"[rank] matrix recall: backend={meta['backend']} dim={meta['dim']} "
              f"k={recall_k} ({time.time()-t0:.1f}s)", flush=True)
    else:
        backend = TfidfBackend.load(os.path.join(artifacts, "tfidf"))
        print(f"[rank] inline recall: backend={meta['backend']} dim={backend.dim}", flush=True)

    scored, n, encoded = [], 0, 0
    for c in stream_candidates(candidates):
        n += 1
        cid = c["candidate_id"]
        title = c.get("profile", {}).get("current_title", "")
        tier = title_tier(title)
        if has_matrix:
            if not (cid in recall_ids or tier >= 0.72):
                continue
            feat = derive(c)
            res = score_candidate(feat, semantic=id2sim.get(cid, 0.0))
        else:
            text = experience_text(c)
            if tier < 0.35 and not any(term in text.lower() for term in _RECALL_TERMS):
                continue  # cheap recall gate: cannot be a top-100 fit
            feat = derive(c)
            sim = float(backend.encode_one(feat["exp_text"]) @ qn); encoded += 1
            res = score_candidate(feat, semantic=min(1.0, sim / 0.45))
        if res["score"] > 0:  # honeypots are 0 -> excluded
            scored.append(res)

    for r in scored:
        r["rscore"] = round(r["score"], 4)
    # sort by (score desc, candidate_id asc) => satisfies validator tie-break rule
    scored.sort(key=lambda r: (-r["rscore"], r["candidate_id"]))
    top = scored[:keep]

    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])
        for i, r in enumerate(top, 1):
            w.writerow([r["candidate_id"], i, f"{r['rscore']:.4f}", generate(r, i, keep)])

    print(f"[rank] scored {len(scored)}/{n} (encoded {encoded}); wrote top-{len(top)} "
          f"to {out} in {time.time()-t0:.1f}s", flush=True)
    return {"n": n, "scored": len(scored), "written": len(top), "seconds": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--recall-k", type=int, default=5000)
    args = ap.parse_args(argv)
    rank(args.candidates, args.artifacts, args.out, recall_k=args.recall_k)


if __name__ == "__main__":
    main()
