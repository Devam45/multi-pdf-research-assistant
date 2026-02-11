from src.multi_loader import load_documents_from_directory
from src.splitter import split_documents
from src.embeddings import get_embedding_model
from src.vectordb import create_vectorstore
from src.qa import answer_question


def main():
    print("🔄 Loading documents from data/ directory...")

    docs = load_documents_from_directory("data")

    if not docs:
        raise ValueError("❌ No documents loaded. Check your data/ folder structure.")

    print(f"✅ Loaded {len(docs)} documents")

    print("✂️ Splitting documents into chunks...")
    chunks = split_documents(docs)
    print(f"✅ Created {len(chunks)} chunks")

    print("🧠 Creating embedding model...")
    embed_model = get_embedding_model()

    print("📦 Building vector database...")
    vectordb = create_vectorstore(chunks, embed_model)

    print("\n🚀 Ready! Ask your questions below.\n")

    while True:
        query = input("Ask a question (or type 'exit'): ")

        if query.lower() == "exit":
            print("👋 Exiting...")
            break

        answer, sources = answer_question(vectordb, query)

        print("\nAnswer:\n")
        print(answer)

        if sources:
            print("\nSources:")
            for src in sources:
                print(f"- {src}")

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
