from unittest.mock import patch, MagicMock

import pymupdf

from src.pipeline import RAGPipeline


def make_pdf(directory, paper_id, text):
    path = directory / f"{paper_id}.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    doc.save(str(path))
    doc.close()


def fake_embed_texts(texts):
    return [[float(len(t))] for t in texts]


def fake_embed_query(query):
    return [float(len(query))]


@patch("src.pipeline.Generator")
@patch("src.pipeline.EmbeddingModel")
def test_pipeline_build_index_and_query(mock_embedding_cls, mock_generator_cls, tmp_path):
    mock_embedding = MagicMock()
    mock_embedding.embed_texts.side_effect = fake_embed_texts
    mock_embedding.embed_query.side_effect = fake_embed_query
    mock_embedding_cls.return_value = mock_embedding

    mock_generator = MagicMock()
    mock_generator.generate.return_value = {"answer": "Paris.", "sources": [], "context_used": []}
    mock_generator_cls.return_value = mock_generator

    pdf_dir = tmp_path / "raw"
    pdf_dir.mkdir()
    make_pdf(pdf_dir, "paper1", "Premier document suffisamment long pour ne pas etre ignore par le filtre.")
    make_pdf(pdf_dir, "paper2", "Deuxieme document suffisamment long pour passer le filtre de longueur minimale.")
    make_pdf(pdf_dir, "paper3", "Troisieme document qui complete ce jeu de test d'integration du pipeline.")

    pipeline = RAGPipeline(config={
        "use_reranker": False,
        "pdf_dir": str(pdf_dir),
        "index_dir": str(tmp_path / "index"),
    })
    assert not pipeline.is_ready

    stats = pipeline.build_index(["paper1", "paper2", "paper3"])
    assert stats["nb_papers"] == 3
    assert stats["nb_chunks"] > 0
    assert pipeline.is_ready

    result = pipeline.query("quelle est la capitale de la France ?")
    assert result["answer"] == "Paris."
    mock_generator.generate.assert_called_once()
