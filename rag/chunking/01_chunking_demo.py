# -----------------------------------------
# Why Chunking Matters: Three Failure Modes
# -----------------------------------------

text = (
    "A Glue job fails when one of its Spark executors runs out of memory. "
    "If the job keeps failing, switch to G.2X workers, which provide 32 GB. "
    "AccessDenied errors on S3 mean the job role lacks a permission. "
    "Snowflake warehouses are sized from X-Small upwards."
)

print("\nORIGINAL TEXT:\n")
print(text)

# ---------------------------------------------------
# Failure mode 1: Broken chunks (cut in the middle)
# ---------------------------------------------------
print("\n" + "=" * 70)
print("FAILURE MODE 1: BROKEN CHUNKS")
print("=" * 70)

broken_chunk_1 = "A Glue job fails when one of its Spark executors runs out of memory. If the job keeps failing, switch to"
broken_chunk_2 = "G.2X workers, which provide 32 GB."

print("\nChunk 1:")
print(broken_chunk_1)

print("\nChunk 2:")
print(broken_chunk_2)

print("\nProblem:")
print("- Chunk 1 ends in the middle of a sentence")
print("- Chunk 2 loses the full context")


# ---------------------------------------------------
# Failure mode 2: Chunk too large (mixed topics)
# ---------------------------------------------------
print("\n" + "=" * 70)
print("FAILURE MODE 2: CHUNK TOO LARGE")
print("=" * 70)

large_chunk = (
    "Glue memory: switch to G.2X workers (32 GB) if executors run out of memory. "
    "S3 AccessDenied: check the job role, bucket policy and KMS key policy. "
    "Snowflake: size warehouses from X-Small upwards."
)

print("\nLarge Chunk:")
print(large_chunk)

print("\nProblem:")
print("- Multiple unrelated topics are mixed together")
print("- Retrieval for a Glue memory question may become weak")


# ---------------------------------------------------
# Failure mode 3: Chunk too small (missing context)
# ---------------------------------------------------
print("\n" + "=" * 70)
print("FAILURE MODE 3: CHUNK TOO SMALL")
print("=" * 70)

small_chunk = "Use 32 GB."

print("\nSmall Chunk:")
print(small_chunk)

print("\nProblem:")
print("- Looks precise, but context is missing")
print("- Which job?")
print("- Which worker type?")
print("- Under what conditions?")


# ---------------------------------------------------
# Good chunk example
# ---------------------------------------------------
print("\n" + "=" * 70)
print("GOOD CHUNK EXAMPLE")
print("=" * 70)

good_chunk = (
    "A Glue job fails when one of its Spark executors runs out of memory. "
    "If the job keeps failing, switch to G.2X workers, which provide 32 GB."
)

print("\nGood Chunk:")
print(good_chunk)

print("\nWhy this is better:")
print("- Sentence is complete")
print("- Topic is focused")
print("- Context is preserved")
