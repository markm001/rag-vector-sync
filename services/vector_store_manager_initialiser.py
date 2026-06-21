from hashing.file_hasher import FileHasherService
from loader.document_loader import DocumentLoader
from model.model import Configuration
from services import VectorStoreManager
from store.vector_store import VectorStore
from util.factory import create_embeddings


class VectorStoreManagerInitialiser:
    """Returns a VectorStoreManager object from the provided Configuration object"""
    @staticmethod
    def create(configuration:Configuration) -> VectorStoreManager:
        document_loader = DocumentLoader(
            configuration.knowledge_directory
        )

        vector_store = VectorStore(
            configuration.database_directory,
            configuration.chunk_size,
            configuration.chunk_overlap
        )

        file_hasher_service = FileHasherService(configuration.metadata_file)
        embeddings = create_embeddings(configuration.model, configuration.temperature)

        return VectorStoreManager(
            document_loader=document_loader,
            vector_store=vector_store,
            embeddings=embeddings,
            file_hasher_service=file_hasher_service
        )