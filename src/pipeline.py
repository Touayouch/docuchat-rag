import logging
import time
from typing import List

from src import config as default_config
from src.chunking import TextChunker
from src.embeddings import EmbeddingModel
from src.generator import Generator
from src.ingestion import DocumentLoader
from src.reranker import Reranker
from src.retriever import Retriever
from src.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestre l'ensemble du pipeline RAG, de l'ingestion a la generation."""

    def __init__(self, config: dict = None):
        cfg = {
            "chunk_size": default_config.CHUNK_SIZE,
            "chunk_overlap": default_config.CHUNK_OVERLAP,
            "embedding_model": default_config.EMBEDDING_MODEL,
            "embedding_device": default_config.EMBEDDING_DEVICE,
            "vectorstore_backend": default_config.VECTORSTORE_BACKEND,
            "k_retrieve": default_config.K_RETRIEVE,
            "k_final": default_config.K_FINAL,
            "use_reranker": default_config.USE_RERANKER,
            "reranker_model": default_config.RERANKER_MODEL,
            "llm_model": default_config.LLM_MODEL,
            "llm_base_url": default_config.LLM_BASE_URL,
        }
        if config:
            cfg.update(config)
        self.config = cfg

        self.loader = DocumentLoader()
        self.chunker = TextChunker(cfg["chunk_size"], cfg["chunk_overlap"])
        self.embedding_model = EmbeddingModel(cfg["embedding_model"], cfg["embedding_device"])
        self.vectorstore = VectorStore(self.embedding_model, backend=cfg["vectorstore_backend"])
        self.reranker = Reranker(cfg["reranker_model"]) if cfg["use_reranker"] else None
        self.retriever = Retriever(
            self.vectorstore, self.reranker, k_retrieve=cfg["k_retrieve"], k_final=cfg["k_final"]
        )
        self.generator = Generator(cfg["llm_model"], cfg["llm_base_url"])

        self._nb_chunks_indexed = 0

    def index_documents(self, file_paths: List[str]) -> dict:
        """Orchestre load -> chunk -> embed -> index. Retourne des stats d'indexation."""
        start = time.time()

        documents = []
        for path in file_paths:
            documents.extend(self.loader.load(path))

        chunks = self.chunker.split(documents)
        self.vectorstore.index(chunks)
        self._nb_chunks_indexed += len(chunks)

        stats = {
            "nb_documents": len(file_paths),
            "nb_chunks": len(chunks),
            "temps_indexation": round(time.time() - start, 2),
        }
        logger.info("indexation terminee: %s", stats)
        return stats

    def query(self, question: str) -> dict:
        """Orchestre retrieve -> rerank -> generate. Retourne le dict du Generator."""
        chunks = self.retriever.retrieve(question)
        return self.generator.generate(question, chunks)

    def reset(self) -> None:
        """Vide le vectorstore."""
        self.vectorstore.clear()
        self._nb_chunks_indexed = 0

    @property
    def is_ready(self) -> bool:
        """True si au moins un document est indexe."""
        return self._nb_chunks_indexed > 0
