from langchain_community.vectorstores import Chroma

def create_vectorstore(documents, embedding_model):
    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )
    vectordb.persist()
    return vectordb
