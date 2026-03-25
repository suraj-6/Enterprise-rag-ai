# retrieval/retriever.py

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever   # gives us the | pipe operator
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from typing import List


def create_retriever(vector_store: FAISS, documents: list = None):

    faiss_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    bm25_retriever = BM25Retriever.from_documents(documents, k=4)

    class HybridRetriever(BaseRetriever):
        """
        Extends BaseRetriever so LangChain's | pipe operator works.
        BaseRetriever requires us to implement _get_relevant_documents().
        """

        def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: CallbackManagerForRetrieverRun = None
        ) -> List[Document]:
            # Get top 4 from each retriever
            bm25_docs  = bm25_retriever.invoke(query)
            faiss_docs = faiss_retriever.invoke(query)

            # Merge and deduplicate
            seen, unique = set(), []
            for doc in bm25_docs + faiss_docs:
                key = doc.page_content[:200]
                if key not in seen:
                    seen.add(key)
                    unique.append(doc)

            return unique[:6]

    return HybridRetriever()