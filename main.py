from pathlib import Path

from hashing.file_hasher import FileHasherService
from loader.config_loader import ConfigLoader
from loader.document_loader import DocumentLoader
from services.vector_store_manager import VectorStoreManager
from store.vector_store import VectorStore
from util.factory import create_embeddings


def main():
    configuration = ConfigLoader.load("config.json")

    metadata_path = Path(configuration.metadata_file)

    document_loader = DocumentLoader(
        configuration.knowledge_directory
    )

    vector_store = VectorStore(
        configuration.database_directory,
        configuration.chunk_size,
        configuration.chunk_overlap
    )

    file_hasher_service = FileHasherService(metadata_path)

    embeddings = create_embeddings(configuration.model, configuration.temperature)

    manager = VectorStoreManager(
        document_loader=document_loader,
        vector_store=vector_store,
        embeddings=embeddings,
        file_hasher_service=file_hasher_service
    )
    manager.load()


if __name__ == "__main__":
    main()