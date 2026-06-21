from pathlib import Path
from langchain_core.documents import Document

from store.vector_store import remove_stale_documents


class VectorStoreSynchronizer:
    """Synchronizes changed documents with a vector store."""
    def __init__(self, vector_store):
        self._vector_store = vector_store

    def synchronize(self,chroma,documents: list[Document],changed_files: list[Path]) -> None:
        remove_stale_documents(chroma, changed_files)

        updated_documents = [
            doc for doc in documents
            if Path(doc.metadata["source"]) in changed_files
        ]

        self._vector_store.update_documents(
            chroma,
            updated_documents,
        )