"""
retriever.py — Semantic Search
Loads the pre-built FAISS index from disk and retrieves the most
relevant document chunks for a given query. Used by app.py at query time.
"""

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Constants ─────────────────────────────────────────────────────────────────

SCORE_THRESHOLD = 0.4   # Below this, no relevant doc exists — return fallback
TOP_K           = 2     # Number of chunks to retrieve per query
MODEL_NAME      = "all-MiniLM-L6-v2"  # Must match what indexer.py used

HERE       = Path(__file__).resolve().parent
INDEX_PATH = HERE / "index.faiss"      # written by indexer.py
DOCS_PATH  = HERE / "documents.json"


class Retriever:

    def __init__(self):
        if not INDEX_PATH.exists() or not DOCS_PATH.exists():
            raise SystemExit(
                f"Index not found in {HERE}.\n"
                "Run Phase A first:  python rag/rag-pipeline/indexer.py"
            )

        print("Loading embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)

        print("Loading FAISS index from disk...")
        self.index = faiss.read_index(str(INDEX_PATH))

        print("Loading documents metadata...")
        with open(DOCS_PATH, "r") as f:
            self.documents = json.load(f)

        print(f"Retriever ready. {self.index.ntotal} documents loaded.\n")

    def retrieve(self, query: str):
        """
        Search the index for the most relevant documents.

        Returns a list of dicts with text, score, and source.
        Returns None if no relevant document exceeds the score threshold.
        """
        # Embed the query — same model as indexing
        q_vector = self.model.encode([query], normalize_embeddings=True)
        q_vector = np.array(q_vector).astype("float32")

        # Search FAISS
        scores, indices = self.index.search(q_vector, TOP_K)

        # Keep only hits above the threshold. FAISS pads with idx == -1
        # when fewer than TOP_K vectors exist, so skip those too.
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or float(score) < SCORE_THRESHOLD:
                continue
            results.append({
                "text":   self.documents[idx]["text"],
                "score":  round(float(score), 2),
                "source": self.documents[idx]["id"],
            })

        # Nothing cleared the bar — caller should fall back rather than guess
        return results or None
