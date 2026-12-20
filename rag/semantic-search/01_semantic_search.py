"""
Semantic search from scratch: sentence-transformer embeddings + a FAISS index.

Matches Chapter 9: vectors are normalised to unit length and stored in an
IndexFlatIP index, so the inner product FAISS returns IS the cosine similarity
(higher = more similar). Results below the similarity threshold are treated as
noise rather than passed to an LLM.

Run: python rag/semantic-search/01_semantic_search.py   (no API key needed)
"""

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dimensional, fast, runs locally
SIMILARITY_THRESHOLD = 0.40       # starting point for all-MiniLM-L6-v2: tune on your own data
TOP_K = 3

# Step 1: A small knowledge base. Each string is one "document".
documents = [
    "Executor heap exhaustion in AWS Glue: the job is killed with exit status 137 "
    "when a Spark executor runs out of memory.",
    "Glue jobs fail with AccessDenied when the IAM role is missing s3:GetObject on the source bucket.",
    "Job bookmarks let AWS Glue skip data it has already processed on the next run.",
    "Skewed joins push most rows onto one partition; repartition or salt the join key to spread the load.",
    "Increase the worker type from G.1X to G.2X to give each Glue executor more memory.",
    "Snowflake zero-copy cloning creates an instant copy of a table without duplicating storage.",
    "Kafka partitions are the unit of parallelism; partition count cannot be decreased.",
    "Airflow's CeleryExecutor distributes tasks across a pool of worker machines.",
]

# Step 2: Indexing (done once). Embed every document, normalised to unit length.
model = SentenceTransformer(MODEL_NAME)
doc_embeddings = model.encode(documents, normalize_embeddings=True).astype("float32")  # FAISS needs float32

# Step 3: Build a FAISS index. IndexFlatIP = exact inner-product search;
# on unit-length vectors the inner product equals cosine similarity.
dimension = doc_embeddings.shape[1]  # 384
index = faiss.IndexFlatIP(dimension)
index.add(doc_embeddings)

# FAISS stores only vectors; the `documents` list maps result ids back to text.
print(f"Index built: {index.ntotal} vectors of dimension {dimension}.\n")


# Step 4: Retrieval (done per query). Embed the query with the SAME model.
def search(query: str, k: int = TOP_K) -> None:
    query_embedding = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_embedding, k)

    print(f"Query: {query}")
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
        label = "relevant" if score >= SIMILARITY_THRESHOLD else "below threshold"
        print(f"  {rank}. [{score:.3f} {label}]  {documents[idx]}")
    print()


# "ran out of memory" matches "heap exhaustion" with no shared keywords;
# "permission denied" matches "AccessDenied ... IAM role";
# the last query is off-topic, so every result falls below the threshold.
# Note the job-bookmarks document also clears 0.40 for the memory query: the
# threshold is a starting point that you tune on your own queries (Chapter 9).
search("Glue job ran out of memory")
search("permission denied reading from S3")
search("How do I bake sourdough bread?")
