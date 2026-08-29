import logging
from typing import List, Optional

from src.ingestion import DocumentChunk
from src.reranker import Reranker
from src.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """Combine le vectorstore et le reranker pour retourner les chunks les plus pertinents."""

    def __init__(
        self,
        vectorstore: VectorStore,
        reranker: Optional[Reranker] = None,
        k_retrieve: int = 10,
        k_final: int = 3,
    ):
        self.vectorstore = vectorstore
        self.reranker = reranker
        self.k_retrieve = k_retrieve
        self.k_final = k_final

    def retrieve(self, query: str) -> List[DocumentChunk]:
        """Recupere puis, si possible, reranke les chunks les plus pertinents pour la requete."""
        chunks = self.vectorstore.search(query, k=self.k_retrieve)
        logger.info("retrieval: %d chunk(s) recuperes", len(chunks))

        if self.reranker is None:
            return chunks

        return self.reranker.rerank(query, chunks, top_k=self.k_final)
