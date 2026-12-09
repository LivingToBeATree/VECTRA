from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from service.retriever import RetrieverService


@patch("service.retriever.chromadb.PersistentClient")
@patch("service.retriever.SentenceTransformerEmbeddingFunction")
def test_search_returns_documents(
    mock_embedding,
    mock_client,
):
    collection = MagicMock()
    collection.count.return_value = 2
    collection.query.return_value = {
        "documents": [["Document A", "Document B"]],
        "metadatas": [[{"source": "a"}, {"source": "b"}]],
        "distances": [[0.1, 0.2]],
    }

    mock_client.return_value.get_or_create_collection.return_value = collection

    service = RetrieverService()
    results = service.search("library hours")

    assert len(results) == 2
    assert results[0]["document"] == "Document A"
    assert results[1]["distance"] == 0.2


@patch("service.retriever.chromadb.PersistentClient")
@patch("service.retriever.SentenceTransformerEmbeddingFunction")
def test_search_returns_empty_when_collection_is_empty(
    mock_embedding,
    mock_client,
):
    collection = MagicMock()
    collection.count.return_value = 0

    mock_client.return_value.get_or_create_collection.return_value = collection

    service = RetrieverService()
    results = service.search("library hours")

    assert results == []
    collection.query.assert_not_called()


@patch("service.retriever.chromadb.PersistentClient")
@patch("service.retriever.SentenceTransformerEmbeddingFunction")
def test_search_returns_empty_for_blank_query(
    mock_embedding,
    mock_client,
):
    collection = MagicMock()
    collection.count.return_value = 5

    mock_client.return_value.get_or_create_collection.return_value = collection

    service = RetrieverService()

    assert service.search("   ") == []
    collection.query.assert_not_called()


@patch("service.retriever.chromadb.PersistentClient")
@patch("service.retriever.SentenceTransformerEmbeddingFunction")
def test_add_documents_upserts_in_batches(
    mock_embedding,
    mock_client,
):
    collection = MagicMock()
    mock_client.return_value.get_or_create_collection.return_value = collection

    service = RetrieverService()
    service.add_documents(
        ["d1", "d2", "d3"],
        [{}, {}, {}],
        ["1", "2", "3"],
        batch_size=2,
    )

    assert collection.upsert.call_count == 2
    assert collection.upsert.call_args_list[0].kwargs["ids"] == ["1", "2"]
    assert collection.upsert.call_args_list[1].kwargs["ids"] == ["3"]


@patch("service.retriever.chromadb.PersistentClient")
@patch("service.retriever.SentenceTransformerEmbeddingFunction")
def test_reset_recreates_collection(
    mock_embedding,
    mock_client,
):
    mock_client.return_value.get_or_create_collection.return_value = MagicMock()

    service = RetrieverService()
    service.reset()

    mock_client.return_value.delete_collection.assert_called_once_with("vectra")
    assert mock_client.return_value.get_or_create_collection.call_count == 2


@patch("service.retriever.chromadb.PersistentClient")
@patch("service.retriever.SentenceTransformerEmbeddingFunction")
def test_add_documents_rejects_mismatched_lengths(
    mock_embedding,
    mock_client,
):
    service = RetrieverService()

    with pytest.raises(ValueError, match="equal lengths"):
        service.add_documents(
            ["d1"],
            [],
            ["1"],
        )


@patch("service.retriever.chromadb.PersistentClient")
@patch("service.retriever.SentenceTransformerEmbeddingFunction")
def test_constructor_accepts_custom_path(
    mock_embedding,
    mock_client,
    tmp_path: Path,
):
    RetrieverService(path=tmp_path)

    mock_client.assert_called_once_with(path=str(tmp_path))
