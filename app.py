import os
from contextlib import closing

import streamlit as st
from dotenv import load_dotenv

from consumer_search import (
    INDEX, ROOT, SYSTEM, answer_text, build_index, collection_for_client, dense_folder,
    evidence_blocks, open_index, search, sources_for_next_turn,
)

st.set_page_config(page_title="Consumer Protection Assistant", page_icon="⚖️", layout="wide")
st.title("⚖️ Indian Consumer Protection RAG Assistant")
load_dotenv(ROOT / ".env")

if not INDEX.exists():
    st.info("Extract your documents into Data/raw to build the page index.")
    if st.button("Build page index"):
        try:
            with st.spinner("Reading documents…"):
                build_index(ROOT / "Data" / "raw")
        except Exception as error:
            st.error(str(error))
        else:
            st.rerun()
    st.stop()

with closing(open_index()) as db:
    titles = dict(db.execute("SELECT id, title FROM sources ORDER BY title"))

with st.sidebar:
    st.header("🔑 Configuration")
    gemini_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    selected = st.selectbox("Search in a document", [None, *titles],
                            format_func=lambda key: titles.get(key, "All documents"))
    st.caption(f"{len(titles)} documents")
    use_dense = dense_folder().is_dir() and st.checkbox("Include MiniLM semantic search", value=True)


@st.cache_resource(show_spinner="Connecting to local Qdrant database...")
def load_qdrant_retriever(folder, index_version):
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_qdrant import QdrantVectorStore, RetrievalMode
    from qdrant_client import QdrantClient

    # The version is part of the cache key when the notebook rebuilds the index.
    client_dense = QdrantClient(path=str(folder))
    try:
        with closing(open_index()) as db:
            collection_name = collection_for_client(client_dense, db)
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": True},
        )
        qdrant_dense = QdrantVectorStore(
            client=client_dense, collection_name=collection_name,
            embedding=embeddings, retrieval_mode=RetrievalMode.DENSE,
        )
        return qdrant_dense.as_retriever(search_kwargs={"k": 28})
    except Exception:
        client_dense.close()
        raise


retriever = None
if use_dense:
    try:
        retriever = load_qdrant_retriever(dense_folder(), INDEX.stat().st_mtime_ns)
    except Exception as error:
        st.sidebar.info(f"Using local text search. Qdrant is unavailable ({type(error).__name__}).")


def format_docs(db, docs, question, previous_question):
    from langchain_core.messages import HumanMessage

    # The same retrieved text and scan images go into one model request.
    return [HumanMessage(content=evidence_blocks(db, question, docs, previous_question))]


def create_rag_chain(gemini_key):
    from langchain.chat_models import init_chat_model
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", SYSTEM),
        MessagesPlaceholder("context"),
    ])
    llm = init_chat_model("google_genai:" + os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                          api_key=gemini_key, temperature=0)
    rag_chain = prompt_template | llm | StrOutputParser()
    return rag_chain


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        old_pages = message.pop("pages", ())
        if message["role"] == "assistant" and old_pages:
            content = message["content"]
            if content.startswith("I found the following source pages."):
                content = "A Gemini API key was needed to answer this question."
            content = content.removesuffix(" The retrieved pages are available below.")
            message["content"] = answer_text(content, len(old_pages))
        st.markdown(message["content"])

# If a key was missing, continue the same question when the user enters it.
user_query = st.chat_input("Ask about Consumer Protection Rules...")
pending = st.session_state.get("pending_answer")
if user_query:
    st.session_state.pop("pending_answer", None)
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
elif pending and gemini_key:
    user_query, selected = st.session_state.pop("pending_answer")
elif pending:
    st.info("Enter your Gemini API key in the sidebar to answer your question.")

if user_query:
    last = next((m for m in reversed(st.session_state.messages) if m.get("focus")), {})
    previous_question = last.get("question", "")
    previous_sources = last.get("focus", [])

    with st.chat_message("assistant"), st.spinner("Answering…"), closing(open_index()) as db:
        try:
            retrieved_docs, direct_reply = search(
                db, user_query, previous_question, previous_sources, selected, retriever
            )
        except Exception:
            if retriever is None:
                raise
            st.sidebar.info("Using local text search for this question.")
            retrieved_docs, direct_reply = search(db, user_query, previous_question, previous_sources, selected)

        if direct_reply:
            answer = direct_reply  # An exact table row or a request to clarify the document.
        elif not retrieved_docs:
            answer = "I couldn't find that in the documents. Which rule or advisory do you mean?"
        elif not gemini_key:
            st.session_state.pending_answer = (user_query, selected)
            st.info("Enter your Gemini API key in the sidebar to answer your question.")
            st.stop()
        else:
            try:
                rag_chain = create_rag_chain(gemini_key)
                context = format_docs(db, retrieved_docs, user_query, previous_question)
                answer = rag_chain.invoke({"context": context})
                if not answer:
                    answer = "Gemini returned an empty answer. Please try again."
            except Exception as error:
                answer = f"Gemini could not answer ({type(error).__name__}). Check your key and try again."

        visible = answer_text(answer, len(retrieved_docs)) or "I couldn't answer that from the documents."
        st.markdown(visible)
        st.session_state.messages.append({
            "role": "assistant", "content": visible, "question": user_query,
            "focus": sources_for_next_turn(answer, retrieved_docs),
        })
