import streamlit as st
import tempfile
import os

from src.multi_loader import load_documents_from_directory
from src.splitter import split_documents
from src.embeddings import get_embedding_model
from src.vectordb import create_vectorstore
from src.qa import answer_question


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Multi-Document Research Assistant",
    layout="wide"
)

st.title("📂🧠 Multi-Document Research Assistant")
st.caption("Ask questions across multiple document types using local RAG (no LLM).")


# --------------------------------------------------
# Session state initialization
# --------------------------------------------------
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------------------------
# Sidebar: Document Upload
# --------------------------------------------------
with st.sidebar:
    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload one or more documents",
        type=["pdf", "txt", "md", "pptx", "xlsx"],
        accept_multiple_files=True
    )

    if uploaded_files and st.session_state.vectordb is None:
        with st.spinner("Indexing documents..."):

            # Create temporary directory
            with tempfile.TemporaryDirectory() as temp_dir:

                # Save uploaded files into temp_dir
                for file in uploaded_files:
                    file_path = os.path.join(temp_dir, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.read())

                # Load documents (recursive)
                docs = load_documents_from_directory(temp_dir)

                if not docs:
                    st.error("No valid documents were loaded.")
                    st.stop()

                # Split into chunks
                chunks = split_documents(docs)

                # Create embedding model
                embedding_model = get_embedding_model()

                # Create vector database
                st.session_state.vectordb = create_vectorstore(
                    chunks,
                    embedding_model
                )

        st.success("Documents indexed successfully!")

    if st.button("🗑️ Reset Session"):
        st.session_state.vectordb = None
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------
# Main Chat Interface
# --------------------------------------------------
if st.session_state.vectordb is None:
    st.info("👈 Upload documents from the sidebar to begin.")
else:
    st.markdown("### 💬 Chat")

    # Display previous chat history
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
                    st.session_state.vectordb,
                    user_query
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
