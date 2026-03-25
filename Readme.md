# Enterprise RAG AI

A production-ready Retrieval-Augmented Generation (RAG) system built with LangChain, FastAPI, and Streamlit. Ask questions about your company documents and get accurate answers with source citations.

---

## Features

- **Multi-format document ingestion** — supports PDF, DOCX, and TXT files
- **Hybrid search** — combines BM25 keyword search + FAISS vector search for better retrieval
- **Source citations** — every answer shows which document and page it came from
- **Conversation memory** — follow-up questions remember previous context
- **LLM caching** — identical questions return instantly without API calls
- **Streaming responses** — answers appear word by word in real time
- **REST API** — FastAPI backend with `/ask` and `/ask/stream` endpoints
- **Chat UI** — Streamlit frontend with suggested questions and session management
- **Structured logging** — every request logged to terminal and `app.log`

---

## Project Structure

```
enterprise-rag-ai/
├── app/
│   ├── main.py              # FastAPI backend (POST /ask, POST /ask/stream)
│   └── logger.py            # Centralised logging setup
├── ingestion/
│   ├── loader.py            # Loads PDF, DOCX, TXT from data/raw_docs
│   ├── chunking.py          # Splits documents into chunks
│   └── embedding.py         # HuggingFace sentence embeddings
├── vectordb/
│   └── vector_store.py      # FAISS vector store creation and search
├── retrieval/
│   └── retriever.py         # Hybrid retriever (BM25 + FAISS)
├── rag/
│   ├── rag_chain.py         # RAG chain with memory, caching, streaming
│   └── citations.py         # Extracts source citations from retrieved docs
├── ui/
│   └── streamlit_app.py     # Streamlit chat interface
├── evaluation/
│   └── ragas_eval.py        # RAGAS evaluation (faithfulness, relevancy, precision)
├── tests/
│   ├── test_loader.py
│   ├── test_retriever.py
│   └── test_rag.py
├── data/
│   └── raw_docs/            # Place your PDF, DOCX, TXT files here
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── .env                     # Your API keys (not committed to git)
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Google Gemini 2.5 Flash |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector store | FAISS |
| Keyword search | BM25 (rank-bm25) |
| Framework | LangChain 1.x |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Caching | LangChain InMemoryCache |
| Logging | Python `logging` module |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/yourname/enterprise-rag-ai.git
cd enterprise-rag-ai
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows
source venv/bin/activate            # Mac/Linux
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_google_api_key_here
```

Get your Google API key from [aistudio.google.com](https://aistudio.google.com).

### 5. Add your documents

Place your PDF, DOCX, or TXT files in `data/raw_docs/`:

```
data/raw_docs/
├── doc1.pdf
├── doc2.docx
└── notes.txt
```

---

## Running the Application

You need two terminals, both with the venv activated.

**Terminal 1 — FastAPI backend:**

```bash
uvicorn app.main:app --reload
```

Server starts at `http://127.0.0.1:8000`

**Terminal 2 — Streamlit frontend:**

```bash
streamlit run ui/streamlit_app.py
```

UI opens at `http://localhost:8501`

---

## API Endpoints

### POST `/ask`

Standard question answering — returns full answer at once.

**Request:**
```json
{
  "question": "What is Slack used for?",
  "session_id": "user_123"
}
```

**Response:**
```json
{
  "answer": "Slack is a cloud-based team communication platform...",
  "sources": [
    "doc1.pdf  page 1",
    "doc2.pdf  page 3"
  ]
}
```

### POST `/ask/stream`

Streaming question answering — returns answer tokens as they are generated.

Same request body as `/ask`. Response streams as plain text.

### DELETE `/session/{session_id}`

Clears conversation memory for a session.

### GET `/health`

Health check endpoint.

```json
{ "status": "ok" }
```

### Interactive docs

Visit `http://127.0.0.1:8000/docs` for the full auto-generated API documentation.

---

## Testing

Run the full RAG pipeline test:

```bash
python tests/test_rag.py
```

Expected output:

```
Loaded: doc1.pdf (3 chunk(s))
...
Total documents loaded: 11 chunks from data/raw_docs

Question: What is Slack used for?

Answer: Slack is a cloud-based team communication platform...

Sources:
  - doc1.pdf  page 1
  - doc2.pdf  page 1
```

---

## How It Works

```
User question
      ↓
Hybrid Retriever
  ├── BM25 keyword search   (exact word matches)
  └── FAISS vector search   (semantic matches)
      ↓
Top 6 unique chunks selected
      ↓
Gemini 2.5 Flash LLM
  ├── Context from retrieved chunks
  ├── Chat history (last 3 exchanges)
  └── User question
      ↓
Answer + Source citations
```

---

## Conversation Memory

Each browser tab gets a unique `session_id`. The RAG chain remembers the last 3 exchanges per session so follow-up questions work naturally:

```
User: What is Slack used for?
Bot:  Slack is a team communication platform...

User: What are its limitations?      ← no mention of Slack
Bot:  Slack can create notification overload...  ← understands context
```

Click **New Chat** in the sidebar to start a fresh conversation.

---

## Caching

Identical questions within the same server session return instantly from the in-memory cache without calling the Gemini API. This saves cost and reduces latency.

To use persistent caching across server restarts, update `rag/rag_chain.py`:

```python
from langchain_community.cache import SQLiteCache
set_llm_cache(SQLiteCache(database_path=".langchain_cache.db"))
```

---

## Logs

All requests are logged to both the terminal and `app.log`:

```
2024-01-15 10:23:41 | INFO     | app.main | Starting Enterprise RAG API...
2024-01-15 10:24:01 | INFO     | app.main | Question received | session=abc | q=What is Slack?
2024-01-15 10:24:03 | INFO     | app.main | Response sent | time=1.92s | sources=[...]
2024-01-15 10:24:10 | INFO     | app.main | Response sent | time=0.01s   ← cached!
```

---

## Docker

Build and run with Docker (requires Docker Desktop):

```bash
# Build
docker build -t enterprise-rag .

# Run
docker run -p 8000:8000 -e GOOGLE_API_KEY=your_key_here enterprise-rag
```

---

## Environment Variables

| Variable | Description | Required |
|---|---|---|
| `GOOGLE_API_KEY` | Google AI Studio API key for Gemini | Yes |
| `HF_TOKEN` | HuggingFace token (optional, removes rate limit warning) | No |

---

## Supported File Types

| Format | Loader | Notes |
|---|---|---|
| `.pdf` | PyPDFLoader | One chunk per page, page numbers preserved |
| `.docx` | Docx2txtLoader | Full document as one chunk |
| `.txt` | TextLoader | Full file as one chunk, UTF-8 encoding |

---

## License

MIT License — free to use and modify.