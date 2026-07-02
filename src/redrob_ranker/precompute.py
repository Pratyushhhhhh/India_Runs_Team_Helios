"""Offline precomputation of semantic artifacts (the ONE step allowed net/GPU/>5min).

    python precompute.py --candidates dataset/candidates.jsonl \
        --artifacts artifacts --backend auto [--save-matrix]

Always writes (small): ids.json, jd_vec.npy, meta.json, and (tfidf) tfidf.*.
Writes embeddings.npy [N,dim] only for the sentence-transformers backend or when
--save-matrix is passed (enables the fast vectorized-recall path in rank.py).
Without it, rank.py computes candidate similarities inline (single-JD friendly).
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
from .parse import stream_candidates, experience_text
from .embed import TfidfBackend, SentenceTransformerBackend, tokenize
from . import config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--backend", choices=["auto", "st", "tfidf"], default="auto")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--max-vocab", type=int, default=1500)
    ap.add_argument("--save-matrix", action="store_true",
                    help="persist [N,dim] embedding matrix for fast recall")
    args = ap.parse_args(argv)

    os.makedirs(args.artifacts, exist_ok=True)
    t0 = time.time()
    print("[precompute] reading candidates ...", flush=True)
    ids, texts = [], []
    for c in stream_candidates(args.candidates):
        ids.append(c["candidate_id"]); texts.append(experience_text(c))
    n = len(ids)
    print(f"[precompute] {n} candidates in {time.time()-t0:.1f}s", flush=True)

    backend, name = None, args.backend
    if args.backend in ("auto", "st"):
        try:
            backend = SentenceTransformerBackend(args.model); name = "sentence-transformers"
            print(f"[precompute] {name} ({args.model}) dim={backend.dim}", flush=True)
        except Exception as e:
            if args.backend == "st": raise
            print(f"[precompute] sentence-transformers unavailable ({type(e).__name__}); tfidf", flush=True)
    if backend is None:
        name = "tfidf"
        must = set(tokenize(config.JD_QUERY_TEXT))
        print("[precompute] fitting tfidf ...", flush=True)
        backend = TfidfBackend.fit(texts, max_vocab=args.max_vocab, must_include=must)
        backend.save(os.path.join(args.artifacts, "tfidf"))
        print(f"[precompute] tfidf dim={backend.dim}", flush=True)

    q = backend.encode_one(config.JD_QUERY_TEXT).astype(np.float32)
    np.save(os.path.join(args.artifacts, "jd_vec.npy"), q)
    json.dump(ids, open(os.path.join(args.artifacts, "ids.json"), "w"))

    save_matrix = args.save_matrix or name == "sentence-transformers"
    if save_matrix:
        if name == "sentence-transformers":
            M = backend.encode_many(texts)
        else:
            M = np.zeros((n, backend.dim), dtype=np.float32)
            for i, t in enumerate(texts):
                M[i] = backend.encode_one(t)
        np.save(os.path.join(args.artifacts, "embeddings.npy"), M)

    json.dump({"backend": name, "dim": int(backend.dim), "n": n,
               "model": args.model, "has_matrix": bool(save_matrix)},
              open(os.path.join(args.artifacts, "meta.json"), "w"))
    print(f"[precompute] DONE in {time.time()-t0:.1f}s (backend={name}, "
          f"matrix={'yes' if save_matrix else 'no'}) -> {args.artifacts}/", flush=True)


if __name__ == "__main__":
    main()
