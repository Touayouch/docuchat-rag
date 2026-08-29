from unittest.mock import patch, MagicMock

from src.pipeline import RAGPipeline


def fake_embed_texts(texts):
    return [[float(len(t))] for t in texts]


def fake_embed_query(query):
    return [float(len(query))]


@patch("src.pipeline.Generator")
@patch("src.pipeline.EmbeddingModel")
def test_pipeline_index_and_query(mock_embedding_cls, mock_generator_cls, tmp_path):
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = fake_embed_texts
    mock_embedding.embed_query.side_effect = fake_embed_query
    mock_embedding_cls.return_value = mock_embedding

    mock_generator = MagicMock()
    mock_generator.generate.return_value = {"answer": "Paris.", "sources": [], "context_used": []}
    mock_generator_cls.return_value = mock_generator

    doc_path = tmp_path / "doc.txt"
    doc_path.write_text(
        "Premier paragraphe suffisamment long pour ne pas etre ignore par le chunker de test.\n\n"
        "Deuxieme paragraphe egalement assez long pour passer le filtre de longueur minimale.\n\n"
        "Troisieme paragraphe qui complete le document utilise pour ce test d'integration."
    )

    pipeline = RAGPipeline(config={"use_reranker": False})
    assert not pipeline.is_ready

    stats = pipeline.index_documents([str(doc_path)])
    assert stats["nb_documents"] == 1
    assert stats["nb_chunks"] > 0
    assert pipeline.is_ready

    result = pipeline.query("quelle est la capitale de la France ?")
    assert result["answer"] == "Paris."
    mock_generator.generate.assert_called_once()

    pipeline.reset()
    assert not pipeline.is_ready
