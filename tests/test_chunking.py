from src.chunking import TextChunker
from src.ingestion import DocumentChunk


def test_split_inherits_metadata():
    doc = DocumentChunk(
        text="Ceci est un texte suffisamment long pour etre decoupe en plusieurs morceaux distincts. " * 3,
        metadata={"source": "fichier.txt", "page": None, "type": "txt"},
    )
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.split([doc])

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "fichier.txt"
        assert chunk.metadata["type"] == "txt"
        assert "chunk_id" in chunk.metadata


def test_chunk_ids_are_sequential():
    doc = DocumentChunk(
        text="mot " * 200,
        metadata={"source": "a.txt", "page": None, "type": "txt"},
    )
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)
    chunks = chunker.split([doc])

    ids = [c.metadata["chunk_id"] for c in chunks]
    assert ids == list(range(len(chunks)))


def test_short_chunks_are_dropped():
    doc = DocumentChunk(text="trop court", metadata={"source": "a.txt", "page": None, "type": "txt"})
    chunker = TextChunker(chunk_size=512, chunk_overlap=50)
    chunks = chunker.split([doc])

    assert chunks == []


def test_overlap_between_consecutive_chunks():
    text = "abcdefghij" * 20
    doc = DocumentChunk(text=text, metadata={"source": "a.txt", "page": None, "type": "txt"})
    chunker = TextChunker(chunk_size=50, chunk_overlap=20)
    chunks = chunker.split([doc])

    assert len(chunks) > 1
    tail = chunks[0].text[-20:]
    assert tail in chunks[1].text
