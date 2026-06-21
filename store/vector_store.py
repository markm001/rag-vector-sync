from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def remove_stale_documents(vectorstore: Chroma, changed_files: list[Path]) -> None:
    """Remove outdated chunks from the vector store."""
    print("Removing outdated document chunks...")
    for file in changed_files:
        vectorstore.delete(where={"source": str(file)})


class VectorStore:
    def __init__(self, database_path, chunk_size, chunk_overlap):
        self._database_directory = database_path

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def build_vectorstore(self,documents: list[Document],embeddings: OllamaEmbeddings) -> Chroma:
        """Create a new vector store from documents."""
        chunks = self.splitter.split_documents(documents)

        print("Building vector database...")

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(self._database_directory),
        )

        print("Vector database created.")
        return vectorstore

    def update_documents(self, vectorstore: Chroma,documents: list[Document]) -> None:
        """Add updated document chunks to the vector store."""
        chunks = self.splitter.split_documents(documents)
        vectorstore.add_documents(chunks)

        print("Added updated chunks.")

    def exists(self) -> bool:
        return self._database_directory.exists()

    def load(self, embeddings) -> Chroma:
        return Chroma(
            persist_directory=str(self._database_directory),
            embedding_function=embeddings,
        )