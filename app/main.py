# app/main.py

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import time

load_dotenv()

from app.logger import setup_logger
logger = setup_logger(__name__)

from ingestion.loader import load_documents
from ingestion.chunking import split_documents
from ingestion.embedding import create_embeddings
from vectordb.vector_store import create_faiss_vector_store
from retrieval.retriever import create_retriever
from rag.rag_chain import create_rag_chain


# ── Models ─────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    session_id: str = "default"

class AskResponse(BaseModel):
    answer: str
    sources: list[str]


# ── Build pipeline ─────────────────────────────────────────────────────────────

logger.info("Starting Enterprise RAG API...")

logger.info("Loading documents...")
docs = load_documents()

logger.info("Splitting into chunks...")
chunks = split_documents(docs)

logger.info("Creating embeddings...")
embeddings = create_embeddings()

logger.info("Building vector store...")
vector_store, chunks = create_faiss_vector_store(chunks, embeddings)  # ← fixed

logger.info("Creating retriever...")
retriever = create_retriever(vector_store, documents=chunks)

logger.info("Creating RAG chain...")
rag_chain = create_rag_chain(retriever)

logger.info("RAG pipeline ready")

app = FastAPI(title="Enterprise RAG API", version="1.0.0")


# ── POST /ask ──────────────────────────────────────────────────────────────────

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):

    logger.info(f"Question received | session={request.session_id} | q={request.question}")
    start_time = time.time()

    try:
        response = rag_chain.invoke(
            request.question,
            config={"configurable": {"session_id": request.session_id}}
        )

        answer      = response["answer"]
        source_docs = response["source_documents"]

        sources = list(dict.fromkeys([
            f"{doc.metadata.get('source', 'unknown')}  page {doc.metadata.get('page', '?')}"
            for doc in source_docs
        ]))

        elapsed = round(time.time() - start_time, 2)
        logger.info(f"Response sent | time={elapsed}s | sources={sources}")

        return AskResponse(answer=answer, sources=sources)

    except Exception as e:
        logger.error(f"Error | session={request.session_id} | error={str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /ask/stream ───────────────────────────────────────────────────────────

@app.post("/ask/stream")
async def ask_question_stream(request: AskRequest):

    logger.info(f"Stream request | session={request.session_id} | q={request.question}")

    async def generate():
        try:
            async for chunk in rag_chain.astream(
                request.question,
                config={"configurable": {"session_id": request.session_id}}
            ):
                if "answer" in chunk:
                    yield chunk["answer"]
        except Exception as e:
            logger.error(f"Streaming error | error={str(e)}")
            yield f"Error: {str(e)}"

    return StreamingResponse(generate(), media_type="text/plain")


# ── DELETE /session ────────────────────────────────────────────────────────────

@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    from rag.rag_chain import store
    if session_id in store:
        del store[session_id]
        logger.info(f"Session cleared: {session_id}")
    return {"cleared": session_id}


# ── GET /health ────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok"}