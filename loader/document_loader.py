from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


class DocumentLoader:
    """Loads knowledgebase documents."""
    def __init__(self, knowledge_directory):
        self._knowledge_directory = knowledge_directory

    def load_documents(self) -> list[Document]:
        """Load all text documents from a directory."""
        documents: list[Document] = []

        for file in self._knowledge_directory.glob("*.txt"):
            documents.extend(TextLoader(str(file)).load())

        if not documents:
            raise FileNotFoundError("No text documents found")

        return documents