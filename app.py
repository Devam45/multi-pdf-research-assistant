import streamlit as st
import tempfile
import os

from src.loader import load_pdfs
from src.splitter import split_documents
from src.embeddings import get_embedding_model
from src.vectordb import create_vectorstore
from src.qa import answer_question

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Multi-PDF Research Assistant",
    layout="wide"
)

st.title("📄🧠 Multi-PDF Research Assistant")
st.caption("Ask questions across multiple PDFs using local RAG (no LLM).")

# --------------------------------------------------
# Session state initialization
# --------------------------------------------------
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --------------------------------------------------
# Sidebar: PDF Upload
# --------------------------------------------------
with st.sidebar:
    st.header("📄 Upload PDFs")

    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files and st.session_state.vectordb is None:
        with st.spinner("Indexing PDFs..."):
            with tempfile.TemporaryDirectory() as temp_dir:
                pdf_dir = os.path.join(temp_dir, "pdfs")
                os.makedirs(pdf_dir, exist_ok=True)

                for file in uploaded_files:
                    file_path = os.path.join(pdf_dir, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.read())

                docs = load_pdfs(pdf_dir)
                chunks = split_documents(docs)
                embedding_model = get_embedding_model()
                st.session_state.vectordb = create_vectorstore(
                    chunks, embedding_model
                )

        st.success("PDFs indexed successfully!")

    if st.button("🗑️ Reset Session"):
        st.session_state.vectordb = None
        st.session_state.chat_history = []
        st.experimental_rerun()

# --------------------------------------------------
# Main Chat Interface
# --------------------------------------------------
if st.session_state.vectordb is None:
    st.info("👈 Upload PDFs from the sidebar to begin.")
else:
    st.markdown("### 💬 Chat")

    # Display chat history
    for user_q, assistant_a, sources in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(user_q)

        with st.chat_message("assistant"):
            st.markdown(assistant_a)

            if sources:
                with st.expander("📚 Sources"):
                    for src in sources:
                        st.write(f"- {src}")

    # Chat input
    user_query = st.chat_input(
        "Ask a question about your documents..."
    )

    if user_query:
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                answer, sources = answer_question(
                    st.session_state.vectordb, user_query
                )

            st.markdown(answer)

            if sources:
                with st.expander("📚 Sources"):
                    for src in sources:
                        st.write(f"- {src}")

        # Save conversation
        st.session_state.chat_history.append(
            (user_query, answer, sources)
        )
