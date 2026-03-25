import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.loader import load_documents
from ingestion.chunking import split_documents
from ingestion.embedding import create_embeddings
from vectordb.vector_store import create_faiss_vector_store
from retrieval.retriever import create_retriever


docs = load_documents()

chunks = split_documents(docs)

embeddings = create_embeddings()

vector_store = create_faiss_vector_store(chunks, embeddings)

retriever = create_retriever(vector_store, top_k=5)

query = "What is Slack used for?"

results = retriever.invoke(query)


print("\nQuery:", query)

for i, r in enumerate(results):
    print(f"\nResult {i+1}:")
    print(r.page_content[:300])