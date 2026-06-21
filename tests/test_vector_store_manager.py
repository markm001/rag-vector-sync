from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document
from services.vector_store_manager import VectorStoreManager


@pytest.fixture
def documents():
    return [
        Document(
            page_content="doc1",
            metadata={"source": "file1.txt"},
        ),
        Document(
            page_content="doc2",
            metadata={"source": "file2.txt"},
        ),
    ]


@pytest.fixture
def loader(documents):
    loader = Mock()
    loader.load_documents.return_value = documents
    return loader


@pytest.fixture
def vector_store():
    return Mock()


@pytest.fixture
def embeddings():
    return Mock()


@pytest.fixture
def file_hasher_service():
    return Mock()


@patch("services.vector_store_manager.build_metadata")
def test_load_vectorstore_not_created_return_new_store(
        mock_build_metadata,
        loader,
        vector_store,
        embeddings,
        documents,
        file_hasher_service
):
    expected_metadata = {
        "file1.txt": "hash1"
    }

    manager = VectorStoreManager(loader, vector_store, embeddings, file_hasher_service)
    vector_store.exists.return_value = False
    vector_store.build_vectorstore.return_value = vector_store
    mock_build_metadata.return_value = expected_metadata

    actual_store = manager.load()


    assert actual_store is vector_store

    vector_store.build_vectorstore.assert_called_once_with(
        documents=documents,
        embeddings=embeddings,
    )

    file_hasher_service.save_metadata.assert_called_once_with(
        [Path("file1.txt"), Path("file2.txt")]
    )

    assert manager.metadata == expected_metadata


@patch("services.vector_store_manager.VectorStoreSynchronizer")
@patch("services.vector_store_manager.find_changed_files")
@patch("services.vector_store_manager.confirm")
def test_load_vectorstore_no_changes(
        mock_confirm,
        mock_find_changed_files,
        mock_synchronizer,
        loader,
        vector_store,
        embeddings,
        documents,
        file_hasher_service
):
    store = Mock()

    vector_store.exists.return_value = True
    vector_store.load.return_value = store
    mock_find_changed_files.return_value = []

    manager = VectorStoreManager(loader, vector_store, embeddings, file_hasher_service)
    actual_store = manager.load()

    vector_store.load.assert_called_once_with(embeddings)
    mock_find_changed_files.assert_called_once_with(
        [Path("file1.txt"), Path("file2.txt")],
        manager.metadata,
    )
    file_hasher_service.load_metadata.assert_called_once()
    mock_synchronizer.return_value.synchronize.assert_not_called()
    assert actual_store is store
    mock_confirm.assert_not_called()
    file_hasher_service.save_metadata.assert_not_called()


@patch("services.vector_store_manager.VectorStoreSynchronizer")
@patch("services.vector_store_manager.confirm")
@patch("services.vector_store_manager.find_changed_files")
@patch("services.vector_store_manager.build_metadata")
def test_load_vectorstore_files_changed_accept_and_synchronize_files(
        mock_build_metadata,
        mock_find_changed_files,
        mock_confirm,
        mock_synchronizer,
        loader,
        vector_store,
        embeddings,
        documents,
        file_hasher_service
):
    expected_changed_files = [
        Path("file1.txt"),
    ]
    expected_metadata = {
        "file1.txt": "hash2",
    }

    manager = VectorStoreManager(loader, vector_store, embeddings, file_hasher_service)

    file_hasher_service.load_metadata.return_value = expected_metadata

    vector_store.exists.return_value = True
    vector_store.load.return_value = vector_store
    mock_find_changed_files.return_value = expected_changed_files
    mock_confirm.return_value = True
    mock_build_metadata.return_value = expected_metadata

    actual_store = manager.load()

    mock_confirm.assert_called_once_with(
        expected_changed_files
    )

    mock_synchronizer.return_value.synchronize.assert_called_once_with(
        vector_store,
        documents,
        expected_changed_files
    )

    file_hasher_service.save_metadata.assert_called_once_with(
        [Path("file1.txt"), Path("file2.txt")]
    )

    assert manager.metadata == expected_metadata
    assert actual_store is vector_store


@patch("services.vector_store_manager.VectorStoreSynchronizer")
@patch("services.vector_store_manager.confirm")
@patch("services.vector_store_manager.find_changed_files")
@patch("services.vector_store_manager.build_metadata")
def test_load_vectorstore_files_changed_decline_synchronize_files(
        mock_build_metadata,
        mock_find_changed_files,
        mock_confirm,
        mock_synchronizer,
        loader,
        vector_store,
        embeddings,
        documents,
        file_hasher_service
):
    expected_changed_files = [
        Path("file1.txt"),
    ]
    expected_metadata = {
        "file1.txt": "old_hash"
    }

    manager = VectorStoreManager(loader, vector_store, embeddings, file_hasher_service)

    vector_store.exists.return_value = True
    vector_store.load.return_value = vector_store
    mock_find_changed_files.return_value = expected_changed_files
    file_hasher_service.load_metadata.return_value = expected_metadata
    mock_confirm.return_value = False

    actual_store = manager.load()

    mock_confirm.assert_called_once_with(
        expected_changed_files
    )


    assert actual_store == vector_store
    mock_build_metadata.assert_not_called()
    mock_synchronizer.return_value.synchronize.assert_not_called()
    file_hasher_service.save_metadata.assert_not_called()
    assert manager.metadata == expected_metadata
