import pymupdf
import pytest

from src.ingestion import DocumentLoader


def make_pdf(tmp_path, text="Ceci est un texte de test suffisamment long pour ne pas etre ignore."):
    path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_load_pdf(tmp_path):
    path = make_pdf(tmp_path)
    chunks = DocumentLoader().load(path)
    assert len(chunks) == 1
    assert chunks[0].metadata["page"] == 1
    assert chunks[0].metadata["type"] == "pdf"
    assert "test" in chunks[0].text.lower()


def test_load_pdf_skips_empty_pages(tmp_path):
    path = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()

    chunks = DocumentLoader().load(str(path))
    assert chunks == []


def test_load_txt(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("Un petit paragraphe de test pour la lecture de fichiers texte.")

    chunks = DocumentLoader().load(str(path))
    assert len(chunks) == 1
    assert chunks[0].metadata["page"] is None
    assert chunks[0].metadata["type"] == "txt"


def test_unsupported_format(tmp_path):
    path = tmp_path / "sample.xyz"
    path.write_text("contenu")

    with pytest.raises(ValueError):
        DocumentLoader().load(str(path))


def test_clean_text_collapses_whitespace():
    loader = DocumentLoader()
    dirty = "mot1    mot2\n\n\n\nmot3"
    cleaned = loader._clean_text(dirty)

    assert "mot1 mot2" in cleaned
    assert "\n\n\n" not in cleaned
