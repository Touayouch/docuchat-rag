from unittest.mock import MagicMock

from src.ingestion import DocumentChunk
from src.retriever import Retriever


def make_chunks(n):
    return [
        DocumentChunk(text=f"chunk {i}", metadata={"source": "a.txt", "page": None, "type": "txt"})
        for i in range(n)
    ]


def test_retrieve_without_reranker_returns_k_retrieve_chunks():
    vectorstore = MagicMock()
    vectorstore.search.return_value = make_chunks(10)

    retriever = Retriever(vectorstore, reranker=None, k_retrieve=10, k_final=3)
    results = retriever.retrieve("une question")

    assert len(results) == 10
    vectorstore.search.assert_called_once_with("une question", k=10)


def test_retrieve_with_reranker_returns_k_final_chunks():
    vectorstore = MagicMock()
    vectorstore.search.return_value = make_chunks(10)

    reranker = MagicMock()
    reranker.rerank.return_value = make_chunks(3)

    retriever = Retriever(vectorstore, reranker=reranker, k_retrieve=10, k_final=3)
    results = retriever.retrieve("une question")

    assert len(results) == 3
    reranker.rerank.assert_called_once_with("une question", vectorstore.search.return_value, top_k=3)
