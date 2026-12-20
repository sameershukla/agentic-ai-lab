"""
Chapter 3: meaning as vectors.

Two sentences that share almost no words still score well above an unrelated one.
Downloads all-MiniLM-L6-v2 (about 90 MB) on first run; no API key needed.

Run: python foundations/02_embedding_similarity.py
"""

from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
a, b, c = model.encode(["My Glue job ran out of memory",
                        "Spark executor memory exceeded in Glue",
                        "quarterly sales report for the retail team"])
print(util.cos_sim(a, b).item())   # about 0.51: related, different words
print(util.cos_sim(a, c).item())   # about 0.00: unrelated
