from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from util.factory import create_splitter, create_embeddings


def test_create_embeddings_returns_embeddings():
    expected_model = 'ollama_abc'
    expected_temperature = 0.77

    actual_embeddings = create_embeddings(expected_model, expected_temperature)

    assert actual_embeddings.model == expected_model
    assert actual_embeddings.temperature == expected_temperature
    assert isinstance(actual_embeddings, OllamaEmbeddings)

def test_create_splitter_returns_splitter():
    expected_chunk_size = 69
    expected_chunk_overlap = 42

    actual_splitter = create_splitter(expected_chunk_size, expected_chunk_overlap)

    assert actual_splitter._chunk_size == expected_chunk_size
    assert actual_splitter._chunk_overlap == expected_chunk_overlap
    assert isinstance(actual_splitter, RecursiveCharacterTextSplitter)