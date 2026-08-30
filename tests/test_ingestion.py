import pymupdf

from src.ingestion import PDFLoader


def make_pdf(directory, paper_id, text="Ceci est un texte de test suffisamment long pour ne pas etre ignore par le filtre de longueur minimale."):
    path = directory / f"{paper_id}.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), text)
    doc.save(str(path))
    doc.close()
    return path


def test_load_one_returns_chunk_per_page(tmp_path):
    make_pdf(tmp_path, "paper1")
    loader = PDFLoader(pdf_dir=str(tmp_path))

    chunks = loader.load_one("paper1")

    assert len(chunks) == 1
    assert chunks[0].metadata["paper_id"] == "paper1"
    assert chunks[0].metadata["page"] == 1
    assert "test" in chunks[0].text.lower()


def test_load_one_skips_empty_pages(tmp_path):
    path = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()

    loader = PDFLoader(pdf_dir=str(tmp_path))
    chunks = loader.load_one("empty")

    assert chunks == []


def test_load_all_ignores_missing_files(tmp_path):
    make_pdf(tmp_path, "paper1")
    loader = PDFLoader(pdf_dir=str(tmp_path))

    chunks = loader.load_all(["paper1", "does_not_exist"])

    assert len(chunks) == 1
    assert chunks[0].metadata["paper_id"] == "paper1"


def test_clean_text_collapses_whitespace():
    loader = PDFLoader()
    dirty = "mot1    mot2\n\n\n\nmot3"
    cleaned = loader._clean_text(dirty)

    assert "mot1 mot2" in cleaned
    assert "\n\n\n" not in cleaned
