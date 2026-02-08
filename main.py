from src.loader import load_pdfs
from src.splitter import split_documents
from src.embeddings import get_embedding_model
from src.vectordb import create_vectorstore
from src.qa import answer_question


def main():
    print("Loading PDFs...")
    docs = load_pdfs("data/pdfs")

    if not docs:
        raise ValueError("No PDFs found in data/pdfs")

    print("Splitting documents...")
    chunks = split_documents(docs)

    print("Creating embeddings...")
    embedding_model = get_embedding_model()

    print("Building vector database...")
    vectordb = create_vectorstore(chunks, embedding_model)

    while True:
        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        answer, sources = answer_question(vectordb, query)

        print("\nAnswer:\n")
        print(answer)

        if sources:
            print("\nSources:", ", ".join(sources))


if __name__ == "__main__":
    main()
