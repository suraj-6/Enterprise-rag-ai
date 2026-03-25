# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
# from langchain_classic.chains import create_retrieval_chain
# def create_rag_chain(retriever):
#     """
#     Build a Retrieval-Augmented Generation pipeline.
#     """

#     llm = ChatGoogleGenerativeAI(
#         model="gemini-2.5-flash",
#         temperature=0
#     )

#     prompt = ChatPromptTemplate.from_template(
#         """
#         You are a helpful assistant.

#         Use the context below to answer the question.

#         If the answer is not in the context, say you don't know.

#         Context:
#         {context}

#         Question:
#         {input}

#         Answer:
#         """
#     )

#     # combine retrieved documents
#     document_chain = create_stuff_documents_chain(llm, prompt)

#     # build retrieval pipeline
#     rag_chain = create_retrieval_chain(retriever, document_chain)

#     return rag_chain
# rag/rag_chain.py
# rag/rag_chain.py
# rag/rag_chain.py

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.globals import set_llm_cache
from langchain_community.cache import InMemoryCache
from app.logger import setup_logger

logger = setup_logger(__name__)

# Enable caching — same question asked twice returns instantly from cache
set_llm_cache(InMemoryCache())
logger.info("LLM cache enabled (InMemoryCache)")

# Simple dict-based session memory store
# Key = session_id, Value = list of {"role": ..., "content": ...}
store = {}


def get_session_history(session_id: str) -> list:
    """Returns chat history list for a session, creates empty one if new."""
    if session_id not in store:
        store[session_id] = []
        logger.debug(f"New session created: {session_id}")
    return store[session_id]


def format_docs(docs: list) -> str:
    """Joins retrieved chunks into one string for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(retriever):
    """
    Builds a RAG chain with:
      - Caching    (same question = instant answer from cache)
      - Memory     (follow-up questions remember context)
      - Streaming  (answers stream token by token)
      - Logging    (every request is logged)
    Uses a plain Python class instead of complex LCEL pipes
    so it works reliably on LangChain 1.x.
    """
    logger.info("Building RAG chain...")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        streaming=True
    )

    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.
Use the context below to answer the question.
If the answer is not in the context, say you don't know.
Use the chat history to understand follow-up questions.

Context:
{context}

Chat History:
{chat_history}

Question:
{input}

Answer:
""")

    class RAGChain:

        def invoke(self, question: str, config: dict = None) -> dict:
            """
            Standard invoke — returns full answer at once.
            Called by POST /ask endpoint.
            """

            # Extract session_id from config if provided
            session_id = "default"
            if config and "configurable" in config:
                session_id = config["configurable"].get("session_id", "default")

            # Step 1: retrieve relevant chunks using hybrid search
            source_docs = retriever.invoke(question)

            # Step 2: format chunks into a single context string
            context = format_docs(source_docs)

            # Step 3: get this session's chat history
            history = get_session_history(session_id)

            # Step 4: format last 3 exchanges as readable text
            # We only keep last 6 messages (3 human + 3 assistant)
            # to avoid the prompt getting too long
            history_text = ""
            for msg in history[-6:]:
                role    = msg["role"].title()   # "human" → "Human"
                content = msg["content"]
                history_text += f"{role}: {content}\n"

            # Step 5: run prompt → LLM → parse output
            chain  = prompt | llm | StrOutputParser()
            answer = chain.invoke({
                "input":        question,
                "context":      context,
                "chat_history": history_text
            })

            # Step 6: save this exchange to memory
            history.append({"role": "human",     "content": question})
            history.append({"role": "assistant",  "content": answer})

            logger.info(f"Answer generated | session={session_id}")

            # Return dict with answer + source docs for citations
            return {
                "answer":           answer,
                "source_documents": source_docs
            }

        async def astream(self, question: str, config: dict = None):
            """
            Async streaming version — yields answer tokens one by one.
            Called by POST /ask/stream endpoint.
            """

            session_id = "default"
            if config and "configurable" in config:
                session_id = config["configurable"].get("session_id", "default")

            source_docs  = retriever.invoke(question)
            context      = format_docs(source_docs)
            history      = get_session_history(session_id)

            history_text = ""
            for msg in history[-6:]:
                history_text += f"{msg['role'].title()}: {msg['content']}\n"

            chain       = prompt | llm | StrOutputParser()
            full_answer = ""

            # astream() yields tokens as the LLM generates them
            async for chunk in chain.astream({
                "input":        question,
                "context":      context,
                "chat_history": history_text
            }):
                full_answer += chunk
                # Yield each token as a dict so main.py can extract "answer"
                yield {"answer": chunk}

            # Save to memory only after full answer is complete
            history.append({"role": "human",     "content": question})
            history.append({"role": "assistant",  "content": full_answer})

    logger.info("RAG chain ready")
    return RAGChain()