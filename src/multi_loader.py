from pathlib import Path
import pandas as pd

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredPowerPointLoader,
)
from langchain_core.documents import Document


def load_documents_from_directory(directory: str):
    documents = []

    for file_path in Path(directory).rglob("*"):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()

        try:
            # ---------------- PDF ----------------
            if suffix == ".pdf":
                loader = PyPDFLoader(str(file_path))
                docs = loader.load()

            # ---------------- TXT / MD ----------------
            elif suffix in [".txt", ".md"]:
                loader = TextLoader(str(file_path), encoding="utf-8")
                docs = loader.load()

            # ---------------- PPTX ----------------
            elif suffix == ".pptx":
                loader = UnstructuredPowerPointLoader(str(file_path))
                docs = loader.load()

            # ---------------- XLSX ----------------
            elif suffix == ".xlsx":
                df = pd.read_excel(str(file_path))
                df = df.fillna("")

                docs = []
                for _, row in df.iterrows():
                    row_text = ", ".join(
                        [f"{col}: {row[col]}" for col in df.columns]
                    )
                    docs.append(
                        Document(
                            page_content=row_text,
                            metadata={"source": file_path.name}
                        )
                    )

            else:
                continue

            # Add metadata for non-excel docs
            if suffix != ".xlsx":
                for doc in docs:
                    doc.metadata["source"] = file_path.name

            documents.extend(docs)

        except Exception as e:
            print(f"⚠️ Skipping {file_path.name} due to error: {e}")

    return documents
