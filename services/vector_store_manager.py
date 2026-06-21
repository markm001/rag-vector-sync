from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from hashing.file_hasher import find_changed_files, build_metadata, FileHasherService
from interactions.confirm_interactions import confirm
from loader.document_loader import DocumentLoader
from store.synchronizer import VectorStoreSynchronizer
from store.vector_store import VectorStore


class VectorStoreManager:
    """Coordinates vector store creation and synchronization."""
    def __init__(
            self,
            document_loader:DocumentLoader,
            vector_store:VectorStore,
            embeddings:OllamaEmbeddings,
            file_hasher_service:FileHasherService,
    ) -> None:
        self.document_loader = document_loader
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.file_hasher_service = file_hasher_service

        self.synchronizer = VectorStoreSynchronizer(vector_store)
        self.metadata = {}



    def load(self) -> Chroma:
        documents = self.document_loader.load_documents()

        source_files = [
            Path(doc.metadata["source"])
            for doc in documents
        ]

        if not self.vector_store.exists():
            store = self.vector_store.build_vectorstore(
                documents=documents,
                embeddings=self.embeddings
            )

            self.metadata = build_metadata(source_files)
            self.file_hasher_service.save_metadata(source_files)

            return store

        store = self.vector_store.load(self.embeddings)
        self.metadata = self.file_hasher_service.load_metadata()
        changed_files = find_changed_files(source_files, self.metadata)

        if not changed_files:
            return store

        if not confirm(changed_files):
            return store

        self.synchronizer.synchronize(store, documents, changed_files)
        self.metadata = build_metadata(source_files)
        self.file_hasher_service.save_metadata(source_files)

        return store