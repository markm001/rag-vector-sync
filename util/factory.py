from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_embeddings(model: str, temperature: float) -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=model,
        temperature=temperature,
    )

def create_splitter(chunk_size, chunk_overlap) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )