from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from store.synchronizer import VectorStoreSynchronizer


@pytest.fixture
def chroma():
    return Mock()


@pytest.fixture
def vector_store():
    return Mock()


@pytest.fixture
def synchronizer(vector_store):
    return VectorStoreSynchronizer(vector_store)


@patch("store.synchronizer.remove_stale_documents")
def test_synchronize_documents_changed(
        mock_remove_stale,
        chroma,
        synchronizer
):
    changed_files = [Path("file1.txt")]

    synchronizer.synchronize(
        chroma=chroma,
        documents=[],
        changed_files=changed_files,
    )

    mock_remove_stale.assert_called_once_with(
        chroma,
        changed_files,
    )


@patch("store.synchronizer.remove_stale_documents")
def test_synchronize_updates_only_changed_documents(
    mock_remove_stale,
    vector_store,
    chroma,
    synchronizer
):
    changed_file = Path("file1.txt")

    matching_doc = Document(
        page_content="content",
        metadata={"source": str(changed_file)},
    )

    non_matching_doc = Document(
        page_content="other content",
        metadata={"source": "file2.txt"},
    )

    synchronizer.synchronize(
        chroma=chroma,
        documents=[matching_doc, non_matching_doc],
        changed_files=[changed_file],
    )

    mock_remove_stale.assert_called_once()

    vector_store.update_documents.assert_called_once_with(
        chroma,
        [matching_doc],
    )


def test_synchronize_multiple_changed_documents(
    synchronizer,
    vector_store,
    chroma,
):
    file1 = Path("file1.txt")
    file2 = Path("file2.txt")

    doc1 = Document(
        page_content="content 1",
        metadata={"source": str(file1)},
    )

    doc2 = Document(
        page_content="content 2",
        metadata={"source": str(file2)},
    )

    doc3 = Document(
        page_content="content 3",
        metadata={"source": "file3.txt"},
    )

    synchronizer.synchronize(
        chroma=chroma,
        documents=[doc1, doc2, doc3],
        changed_files=[file1, file2],
    )

    vector_store.update_documents.assert_called_once_with(
        chroma,
        [doc1, doc2],
    )

def test_synchronize_with_empty_list_when_no_documents_match(
    synchronizer,
    vector_store,
    chroma,
):
    doc = Document(
        page_content="content",
        metadata={"source": "file1.txt"},
    )

    synchronizer.synchronize(
        chroma=chroma,
        documents=[doc],
        changed_files=[Path("file2.txt")],
    )

    vector_store.update_documents.assert_called_once_with(
        chroma,
        [],
    )

def test_synchronizer_empty_list_when_changed_files_is_empty(
    synchronizer,
    vector_store,
    chroma,
):
    doc = Document(
        page_content="content",
        metadata={"source": "file1.txt"},
    )

    synchronizer.synchronize(
        chroma=chroma,
        documents=[doc],
        changed_files=[],
    )

    vector_store.update_documents.assert_called_once_with(
        chroma,
        [],
    )


def test_synchronizer_preserves_document_identity(
    synchronizer,
    vector_store,
    chroma,
):
    changed_file = Path("file1.txt")

    document = Document(
        page_content="content",
        metadata={"source": str(changed_file)},
    )

    synchronizer.synchronize(
        chroma=chroma,
        documents=[document],
        changed_files=[changed_file],
    )

    updated_documents = vector_store.update_documents.call_args.args[1]

    assert len(updated_documents) == 1
    assert updated_documents[0] is document


def test_synchronizer_stale_documents_called_before_update_documents(chroma):
    call_order = []

    vector_store = Mock()
    vector_store.update_documents.side_effect = (
        lambda *args, **kwargs: call_order.append("update")
    )

    synchronizer = VectorStoreSynchronizer(vector_store)

    with patch(
        "store.synchronizer.remove_stale_documents",
        side_effect=lambda *args, **kwargs: call_order.append("remove"),
    ):
        synchronizer.synchronize(
            chroma=chroma,
            documents=[],
            changed_files=[],
        )

    assert call_order == ["remove", "update"]