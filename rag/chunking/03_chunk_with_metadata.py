"""
Metadata enrichment: every chunk carries its provenance (Chapter 10).

Each chunk gets source, doc_type, team, last_updated and its chunk_index,
the position of the chunk inside the original document.

Run: python rag/chunking/03_chunk_with_metadata.py   (no API key needed)
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_with_metadata(document: dict, chunk_size: int = 400, overlap: int = 60):
    """
    Split a document into chunks, each carrying full provenance metadata.

    document = {
        "text": "...",
        "source": "runbooks/glue_oom_fix.md",
        "doc_type": "runbook",
        "team": "data-engineering",
        "last_updated": "2025-03-01"
    }
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )
    chunks = splitter.create_documents(
        texts=[document["text"]],
        metadatas=[{
            "source":       document["source"],
            "doc_type":     document["doc_type"],
            "team":         document["team"],
            "last_updated": document["last_updated"],
        }]
    )
    # One input text produces many chunks that share one metadata dict,
    # so record each chunk's position after splitting.
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    return chunks


if __name__ == "__main__":
    runbook = {
        "text": (
            "AWS Glue OOM recovery runbook.\n\n"
            "Step 1: Confirm the failure. Executors killed with exit status 137 ran out of heap "
            "memory. Check the CloudWatch logs for java.lang.OutOfMemoryError before changing "
            "anything.\n\n"
            "Step 2: Increase memory. Switch the worker type from G.1X to G.2X, or raise the "
            "number of workers, so each executor gets more memory.\n\n"
            "Step 3: Reduce partition size. Call df.repartition(200) before wide joins or "
            "groupBy operations on large tables so no single partition overwhelms an executor.\n\n"
            "Step 4: Re-run and monitor. Watch executor memory in the Spark UI for the next run."
        ),
        "source": "runbooks/glue_oom_fix.md",
        "doc_type": "runbook",
        "team": "data-engineering",
        "last_updated": "2025-03-01",
    }

    for chunk in chunk_with_metadata(runbook, chunk_size=200, overlap=30):
        print(chunk.metadata)
        print(chunk.page_content)
        print("-" * 70)
