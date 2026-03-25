# ui/streamlit_app.py

import streamlit as st
import requests
import uuid

API_URL      = "http://127.0.0.1:8000/ask"
STREAM_URL   = "http://127.0.0.1:8000/ask/stream"

SUGGESTED_QUESTIONS = [
    "What is Slack used for?",
    "What is the PERT formula?",
    "What are the steps in CPM?",
    "Why is review important?",
    "Compare Jira and Trello",
    "What are the advantages of Microsoft Teams?",
    "What is Monday.com best for?",
    "How does peer review promote collaboration?",
]

st.set_page_config(page_title="Enterprise RAG", page_icon="📄", layout="wide")

# ── Session ID — unique per browser tab ───────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 Enterprise RAG")
    st.caption("Powered by Gemini + FAISS")

    st.subheader("📚 Documents")
    st.markdown("""
    - `doc1.pdf` — Communication Tools
    - `doc2.pdf` — Project Scheduling Tools
    - `doc3.pdf` — CPM & PERT
    - `doc4.pdf` — Review Importance
    """)

    st.divider()

    # Toggle streaming on/off
    use_streaming = st.toggle("⚡ Streaming responses", value=True)

    st.divider()

    st.subheader("💡 Try asking")
    for question in SUGGESTED_QUESTIONS:
        if st.button(question, use_container_width=True):
            st.session_state["pending_question"] = question

    st.divider()

    # New Chat — clears memory on both client and server
    if st.button("🆕 New Chat", use_container_width=True):
        st.session_state.messages = []
        requests.delete(f"http://127.0.0.1:8000/session/{st.session_state.session_id}")
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main chat ──────────────────────────────────────────────────────────────────
st.title("Enterprise RAG Assistant")
st.caption("Ask questions about your company documents — answers include source citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question_to_ask = None

if "pending_question" in st.session_state:
    question_to_ask = st.session_state.pop("pending_question")

user_input = st.chat_input("Ask a question about your documents...")
if user_input:
    question_to_ask = user_input

if question_to_ask:
    st.session_state.messages.append({"role": "user", "content": question_to_ask})
    with st.chat_message("user"):
        st.markdown(question_to_ask)

    with st.chat_message("assistant"):
        try:
            if use_streaming:
                # ── Streaming mode — words appear one by one ───────────────
                # st.write_stream() handles streaming responses natively
                # It reads the response chunk by chunk and displays each one
                with requests.post(
                    STREAM_URL,
                    json={
                        "question": question_to_ask,
                        "session_id": st.session_state.session_id
                    },
                    stream=True,    # tells requests to stream the response
                    timeout=60
                ) as response:
                    # write_stream displays tokens as they arrive
                    reply = st.write_stream(
                        chunk for chunk in response.iter_content(
                            chunk_size=None, decode_unicode=True
                        ) if chunk
                    )

            else:
                # ── Standard mode — wait for full answer ───────────────────
                with st.spinner("Thinking..."):
                    response = requests.post(
                        API_URL,
                        json={
                            "question": question_to_ask,
                            "session_id": st.session_state.session_id
                        },
                        timeout=60
                    )
                    response.raise_for_status()
                    data    = response.json()
                    answer  = data.get("answer", "No answer returned.")
                    sources = data.get("sources", [])

                    st.markdown(answer)

                    if sources:
                        st.markdown("**Sources:**")
                        pills = " ".join(
                            f'<span style="background:#E1F5EE;color:#085041;'
                            f'padding:2px 10px;border-radius:99px;font-size:12px;'
                            f'margin-right:4px">{s}</span>'
                            for s in sources
                        )
                        st.markdown(pills, unsafe_allow_html=True)

                    reply = answer

        except requests.exceptions.ConnectionError:
            reply = "❌ Cannot connect to API. Make sure FastAPI is running."
            st.error(reply)
        except Exception as e:
            reply = f"❌ Error: {str(e)}"
            st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})

    if user_input is None:
        st.rerun()