import sys

from dotenv import load_dotenv
import os

load_dotenv()
# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.loader import load_documents
from ingestion.chunking import split_documents
from ingestion.embedding import create_embeddings
from vectordb.vector_store import create_faiss_vector_store, search_faiss

docs = load_documents()

chunks = split_documents(docs)
embeddings = create_embeddings()

vector = embeddings.embed_query(chunks[0].page_content)
vector_store = create_faiss_vector_store(chunks,embeddings)
query = "What is Slack used for?"

results = search_faiss(vector_store, query)

print("Total documents:", len(docs))
print("Total chunks:", len(chunks))
print("vector length :",len(vector))
#print("\nPreview:\n")
print(docs[0].page_content[:500])
print("\nQuery:", query)

for i, r in enumerate(results):
    print(f"\nResult {i+1}:")
    print(r.page_content[:300])