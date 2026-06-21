from pathlib import Path
from unittest.mock import patch, MagicMock, call, Mock

import pytest
from langchain_core.documents import Document

from store.vector_store import VectorStore, remove_stale_documents


@pytest.fixture
def database_dir(tmp_path):
    return tmp_path / "vector_db"

@pytest.fixture
def vector_store(database_dir):
    return VectorStore(
        database_path=database_dir,
        chunk_size=100,
        chunk_overlap=0,
    )

@pytest.fixture
def sample_docs():
    return [
        Document(page_content="Content A", metadata={"source": "a.txt"}),
        Document(page_content="Content B", metadata={"source": "b.txt"}),
    ]

@patch("store.vector_store.Chroma")
def test_build_vectorstore_creates_and_returns_store(mock_chroma, vector_store, sample_docs):
    mock_splitter = MagicMock()
    mock_splitter.split_documents.return_value = ["chunk1", "chunk2"]

    vector_store.splitter = mock_splitter

    mock_embeddings = MagicMock()

    mock_instance = MagicMock()
    mock_chroma.from_documents.return_value = mock_instance

    result = vector_store.build_vectorstore(sample_docs, mock_embeddings)


    mock_splitter.split_documents.assert_called_once_with(sample_docs)
    mock_chroma.from_documents.assert_called_once_with(
        documents=["chunk1", "chunk2"],
        embedding=mock_embeddings,
        persist_directory=str(vector_store._database_directory),
    )
    assert result == mock_instance

@patch("store.vector_store.Chroma")
def test_remove_stale_documents_calls_delete(vector_store):
    mock_vs = MagicMock()
    file1 = Path("a.txt")
    file2 = Path("b.txt")

    remove_stale_documents(mock_vs, [file1, file2])

    mock_vs.delete.assert_has_calls([
        call(where={"source": str(file1)}),
        call(where={"source": str(file2)}),
    ], any_order=False)

    assert mock_vs.delete.call_count == 2

def test_update_documents_splits_and_adds(vector_store, sample_docs):
    mock_vs = MagicMock()

    mock_splitter = MagicMock()
    mock_splitter.split_documents.return_value = ["chunkA", "chunkB"]

    vector_store.splitter = mock_splitter

    vector_store.update_documents(mock_vs, sample_docs)

    mock_splitter.split_documents.assert_called_once_with(sample_docs)
    mock_vs.add_documents.assert_called_once_with(["chunkA", "chunkB"])

def test_splitter_initialized_with_config(database_dir):
    vector_store = VectorStore(
        database_path=database_dir,
        chunk_size=123,
        chunk_overlap=45,
    )

    assert vector_store.splitter._chunk_size == 123
    assert vector_store.splitter._chunk_overlap == 45