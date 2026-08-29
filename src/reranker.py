import logging
from typing import List

from sentence_transformers import CrossEncoder

from src.ingestion import DocumentChunk

logger = logging.getLogger(__name__)


class Reranker:
    """Affine la selection de chunks via un cross-encoder (query, chunk)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info("chargement du reranker %s", model_name)
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: List[DocumentChunk], top_k: int = 3) -> List[DocumentChunk]:
        """Retourne top_k chunks tries par score decroissant."""
        if not chunks:
            return []

        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self.model.predict(pairs)

        ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)

        results = []
        for chunk, score in ranked[:top_k]:
            metadata = dict(chunk.metadata)
            metadata["rerank_score"] = float(score)
            results.append(DocumentChunk(text=chunk.text, metadata=metadata))

        logger.info("reranking: %d chunk(s) -> top %d", len(chunks), len(results))
        return results
