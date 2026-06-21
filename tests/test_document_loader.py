import pytest
from pathlib import Path

from sqlalchemy.testing import assert_raises
from unittest.mock import Mock, patch
from langchain_core.documents import Document

from loader.document_loader import DocumentLoader


@pytest.fixture
def sample_files(tmp_path: Path):
    file1 = tmp_path / "a.txt"
    file2 = tmp_path / "b.txt"

    file1.write_text("A")
    file2.write_text("B")

    return [file1, file2]

@pytest.fixture
def document_loader(sample_files):
    return DocumentLoader(sample_files[0].parent)

@patch("loader.document_loader.TextLoader")
def test_load_documents_loads_all_txt_files(text_loader_mock, document_loader):
    text_loader_mock.side_effect = [
        Mock(load=Mock(return_value=[Document(page_content="doc1")])),
        Mock(load=Mock(return_value=[Document(page_content="doc2")])),
    ]

    result = document_loader.load_documents()

    assert [doc.page_content for doc in result] == ["doc1", "doc2"]
    assert text_loader_mock.call_count == 2

@patch("loader.document_loader.TextLoader")
def test_load_documents_no_files(tmp_path,document_loader):
    loader = DocumentLoader(tmp_path)

    with pytest.raises(
            FileNotFoundError,
            match="No text documents found"
    ):loader.load_documents()


@patch("loader.document_loader.TextLoader")
def test_load_documents_combines_multiple_documents_from_each_file(
        text_loader_mock,
        document_loader
):
    text_loader_mock.side_effect = [
        Mock(
            load=Mock(
                return_value=[
                    Document(page_content="doc1"),
                    Document(page_content="doc2"),
                ]
            )
        ),
        Mock(load=Mock(return_value=[Document(page_content="doc3")])),
    ]

    result = document_loader.load_documents()

    assert [doc.page_content for doc in result] == [
        "doc1",
        "doc2",
        "doc3",
    ]