# vectordb/vector_store.py

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import Chroma


def create_faiss_vector_store(chunks, embeddings):
    """
    Create FAISS vector database from document chunks.
    """

    # FAISS.from_documents returns ONE FAISS object — never unpack this line
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Return both so callers can do: vector_store, chunks = create_faiss_vector_store(...)
    return vector_store, chunks


def search_faiss(vector_store, query, k=3):
    results = vector_store.similarity_search(query, k=k)
    return results


def create_chroma_vector_store(chunks, embeddings):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    return vector_store


def search_chroma(vector_store, query, k=3):
    results = vector_store.similarity_search(query, k=k)
    return results