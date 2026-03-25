# # tests/test_rag.py
# import sys, os
# from dotenv import load_dotenv

# load_dotenv()
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from ingestion.loader import load_documents
# from ingestion.chunking import split_documents
# from ingestion.embedding import create_embeddings
# from vectordb.vector_store import create_faiss_vector_store
# from retrieval.retriever import create_retriever
# from rag.rag_chain import create_rag_chain
# from rag.citations import format_citations   # <-- new import

# docs        = load_documents()
# chunks      = split_documents(docs)
# embeddings  = create_embeddings()
# vector_store = create_faiss_vector_store(chunks, embeddings)
# retriever   = create_retriever(vector_store)
# rag_chain   = create_rag_chain(retriever)

# query    = "What is Slack used for?"
# response = rag_chain.invoke(query)

# # Print answer
# print("\nQuestion:", query)
# print("\nAnswer:", response["answer"])

# # Print citations extracted from retrieved chunks
# print("\n" + format_citations(response["source_documents"]))


# # **Expected output after this phase:**
# # ```
# # Question: What is Slack used for?

# # Answer: Slack is a cloud-based team communication platform...

# # Sources:
# #   - doc1.pdf  page 4
# #   - doc2.pdf  page 2
# tests/test_rag.py

import sys
import os
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.loader import load_documents
from ingestion.chunking import split_documents
from ingestion.embedding import create_embeddings
from vectordb.vector_store import create_faiss_vector_store
from retrieval.retriever import create_retriever
from rag.rag_chain import create_rag_chain
from rag.citations import format_citations

docs        = load_documents()
chunks      = split_documents(docs)
embeddings  = create_embeddings()

vector_store = create_faiss_vector_store(chunks, embeddings)

# Phase 11 change: pass chunks to create_retriever so BM25 can index them
# Previously we only passed vector_store — now we pass both
retriever = create_retriever(vector_store, documents=chunks)

rag_chain = create_rag_chain(retriever)

query    = "What is the PERT formula?"
response = rag_chain.invoke(query)

print("\nQuestion:", query)
print("\nAnswer:", response["answer"])
print("\n" + format_citations(response["source_documents"]))