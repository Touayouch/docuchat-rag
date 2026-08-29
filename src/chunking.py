import logging
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LENGTH
from src.ingestion import DocumentChunk

logger = logging.getLogger(__name__)


class TextChunker:
    """Decoupe des DocumentChunk en morceaux de taille controlee pour l'embedding."""

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split(self, documents: List[DocumentChunk]) -> List[DocumentChunk]:
        """Retourne une liste de chunks avec metadonnees heritees."""
        chunks = []
        chunk_id = 0
        for doc in documents:
            for piece in self._splitter.split_text(doc.text):
                if len(piece) < MIN_CHUNK_LENGTH:
                    continue
                metadata = dict(doc.metadata)
                metadata["chunk_id"] = chunk_id
                chunks.append(DocumentChunk(text=piece, metadata=metadata))
                chunk_id += 1

        logger.info("decoupage: %d document(s) -> %d chunk(s)", len(documents), len(chunks))
        return chunks
