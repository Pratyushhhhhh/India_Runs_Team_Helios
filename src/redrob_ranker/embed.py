"""Semantic embedding layer -- pluggable, with graceful fallback.

Backends (same interface: .dim, .encode_one(text)->np.ndarray float32 L2-norm):
  SentenceTransformerBackend  PRIMARY (submission). Small local model
      (BAAI/bge-small-en-v1.5, ~130MB) encodes candidate experience text at
      precompute time; ranking step just loads the saved matrix (no net/GPU).
  TfidfBackend  FALLBACK (numpy-only). Explicit-vocab TF-IDF with concept
      expansion; fully offline. Used automatically when sentence-transformers
      is unavailable. Enough, with the rubric scorer, to surface plain-language
      fits and crush keyword-stuffers.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# concept expansion: map surface terms to shared tags so "recommendation engine"
# and "ranking system" land near each other even under the lexical fallback.
CONCEPT_TAGS = {
    "retrieval_ir": ("retrieval", "search", "ranking", "rank", "recsys",
                     "recommendation", "recommender", "relevance", "matching",
                     "personalization", "personalisation", "bm25", "elasticsearch",
                     "opensearch", "candidate", "ctr"),
    "embeddings": ("embedding", "embeddings", "vector", "faiss", "pinecone",
                   "weaviate", "qdrant", "milvus", "semantic", "similarity",
                   "ann", "nearest"),
    "nlp": ("nlp", "language", "text", "transformer", "transformers", "bert",
            "llm", "llms", "rag"),
    "ml_prod": ("production", "deployed", "scale", "latency", "pipeline",
                "inference", "serving", "throughput", "mlops"),
    "eval": ("ndcg", "mrr", "map", "evaluation", "benchmark", "a/b", "offline"),
}

_TOKEN = re.compile(r"[a-z][a-z0-9+.#]{1,}")
_STOP = set(
    "the a an and or of to in for with on at by from as is are was were be been "
    "this that these those i we you they he she it my our your their his her its "
    "have has had do does did will would can could should may might must not no "
    "but if then than so such into out up down over under again more most other "
    "some any all each both few own same very s t re ve ll d m o years year "
    "experience work working team teams company companies role roles using used".split()
)


def tokenize(text):
    toks = [t for t in _TOKEN.findall((text or "").lower())
            if len(t) > 1 and t not in _STOP]
    tags = []
    tset = set(toks)
    for tag, members in CONCEPT_TAGS.items():
        if tset & set(members):
            tags.append("__" + tag)
    return toks + tags


class TfidfBackend:
    def __init__(self, vocab, idf):
        # dim authoritative from idf; vocab filtered to valid indices so dim,
        # len(idf) and every vocab index are always mutually consistent.
        self.idf = idf.astype(np.float32)
        self.dim = int(self.idf.shape[0])
        self.vocab = {t: i for t, i in vocab.items() if 0 <= i < self.dim}

    def encode_one(self, text):
        counts = {}
        for t in tokenize(text):
            j = self.vocab.get(t)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        v = np.zeros(self.dim, dtype=np.float32)
        for j, c in counts.items():
            v[j] = (1.0 + math.log(c)) * self.idf[j]
        n = float(np.linalg.norm(v))
        if n > 0:
            v /= n
        return v

    @staticmethod
    def fit(text_iter, max_vocab=4000, must_include=()):
        df = Counter()
        n_docs = 0
        for text in text_iter:
            n_docs += 1
            for t in set(tokenize(text)):
                df[t] += 1
        keep = [(t, c) for t, c in df.items() if 4 <= c <= 0.6 * n_docs]
        keep.sort(key=lambda x: -x[1])
        terms = [t for t, _ in keep[:max_vocab]]
        have = set(terms)
        for t in must_include:
            if t not in have and df.get(t, 0) > 0:
                terms.append(t); have.add(t)
        for tag in ("__" + k for k in CONCEPT_TAGS):
            if tag not in have and df.get(tag, 0) > 0:
                terms.append(tag); have.add(tag)
        seen = set()
        terms = [t for t in terms if not (t in seen or seen.add(t))]
        vocab = {t: i for i, t in enumerate(terms)}
        idf = np.zeros(len(vocab), dtype=np.float32)
        for t, i in vocab.items():
            idf[i] = math.log((n_docs + 1) / (df[t] + 1)) + 1.0
        return TfidfBackend(vocab, idf)

    def save(self, path_prefix):
        import json
        with open(path_prefix + ".vocab.json", "w") as f:
            json.dump(self.vocab, f)
        np.save(path_prefix + ".idf.npy", self.idf)

    @staticmethod
    def load(path_prefix):
        import json
        vocab = json.load(open(path_prefix + ".vocab.json"))
        idf = np.load(path_prefix + ".idf.npy")
        return TfidfBackend(vocab, idf)


class SentenceTransformerBackend:
    """Wraps a local sentence-transformers model (used at precompute time)."""

    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_one(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0].astype(np.float32)

    def encode_many(self, texts, batch_size=256):
        return self.model.encode(texts, batch_size=batch_size,
                                 normalize_embeddings=True,
                                 show_progress_bar=True).astype(np.float32)


def make_backend(prefer="auto"):
    if prefer in ("auto", "st"):
        try:
            return SentenceTransformerBackend(), "sentence-transformers"
        except Exception:
            if prefer == "st":
                raise
    return None, "tfidf"
