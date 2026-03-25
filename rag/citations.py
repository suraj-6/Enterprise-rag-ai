# rag/citations.py
import os

def format_citations(source_documents: list) -> str:
    """
    Extract unique citations from retrieved document chunks.
    Each chunk's metadata contains 'source' (filename) and 'page' (page number).

    Returns a formatted string like:
        Sources:
        - doc1.pdf  page 3
        - doc2.pdf  page 7
    """
    seen = set()
    citations = []

    for doc in source_documents:
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", "?")

        # Deduplicate: same file + same page should only appear once
        key = (source, page)
        if key not in seen:
            seen.add(key)
            citations.append(f"  - {source}  page {page}")

    if not citations:
        return "Sources: none found"

    return "Sources:\n" + "\n".join(citations)