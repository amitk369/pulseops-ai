"""AI/ML Engineering module: Pure-Python TF-IDF & Cosine Similarity vector search."""

from collections import Counter
import math
import re


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "with",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with stopword filtering."""
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class TfIdfVectorIndex:
    """In-memory TF-IDF vector index for Retrieval-Augmented Generation (RAG)."""

    def __init__(self) -> None:
        self.docs: list[dict] = []
        self.idf: dict[str, float] = {}
        self.doc_vectors: list[dict[str, float]] = []
        self.doc_norms: list[float] = []

    def fit(self, documents: list[dict]) -> None:
        """Build IDF vocabulary and L2-normalized TF-IDF document vectors."""
        self.docs = list(documents)
        self.idf = {}
        self.doc_vectors = []
        self.doc_norms = []

        n_docs = len(self.docs)
        if n_docs == 0:
            return

        tokenized_docs = [tokenize(d["text"]) for d in self.docs]
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))

        # Smoothed IDF prevents zero division on small corpora
        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }

        for tokens in tokenized_docs:
            vec, norm = self._vectorize_tokens(tokens)
            self.doc_vectors.append(vec)
            self.doc_norms.append(norm)

    def _vectorize_tokens(self, tokens: list[str]) -> tuple[dict[str, float], float]:
        counts = Counter(tokens)
        total = len(tokens) or 1
        vec: dict[str, float] = {}
        sq_sum = 0.0
        for term, cnt in counts.items():
            if term not in self.idf:
                continue
            tf = cnt / total
            weight = tf * self.idf[term]
            vec[term] = weight
            sq_sum += weight * weight
        return vec, math.sqrt(sq_sum)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Rank indexed documents by cosine similarity to the query."""
        if not self.docs:
            return []

        q_vec, q_norm = self._vectorize_tokens(tokenize(query))
        if q_norm == 0.0:
            return []

        scored: list[tuple[float, dict]] = []
        for idx, d_vec in enumerate(self.doc_vectors):
            d_norm = self.doc_norms[idx]
            if d_norm == 0.0:
                continue
            dot = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            if dot <= 0.0:
                continue
            sim = dot / (q_norm * d_norm)
            scored.append((sim, self.docs[idx]))

        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, doc in scored[:top_k]:
            results.append(
                {
                    "doc_id": doc["doc_id"],
                    "doc_type": doc["doc_type"],
                    "service": doc["service"],
                    "severity": doc["severity"],
                    "title": doc["title"],
                    "resolution": doc["resolution"],
                    "similarity": round(score, 4),
                }
            )
        return results
