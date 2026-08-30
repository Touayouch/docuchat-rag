import json
import logging
import time
from pathlib import Path
from typing import List

from src import config as default_config
from src.chunking import TextChunker
from src.embeddings import EmbeddingModel
from src.evaluator import Evaluator
from src.generator import Generator
from src.ingestion import PDFLoader
from src.reranker import Reranker
from src.retriever import Retriever
from src.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestre le pipeline RAG complet, de l'ingestion a l'evaluation."""

    def __init__(self, config: dict = None):
        cfg = {
            "pdf_dir": default_config.PDF_DIR,
            "index_dir": default_config.INDEX_DIR,
            "benchmark_dir": default_config.BENCHMARK_DIR,
            "chunk_size": default_config.CHUNK_SIZE,
            "chunk_overlap": default_config.CHUNK_OVERLAP,
            "embedding_model": default_config.EMBEDDING_MODEL,
            "embedding_device": default_config.EMBEDDING_DEVICE,
            "k_retrieve": default_config.K_RETRIEVE,
            "k_final": default_config.K_FINAL,
            "use_reranker": default_config.USE_RERANKER,
            "reranker_model": default_config.RERANKER_MODEL,
            "llm_model": default_config.LLM_MODEL,
            "llm_base_url": default_config.LLM_BASE_URL,
            "bertscore_model": default_config.BERTSCORE_MODEL,
        }
        if config:
            cfg.update(config)
        self.config = cfg

        self.loader = PDFLoader(cfg["pdf_dir"])
        self.chunker = TextChunker(cfg["chunk_size"], cfg["chunk_overlap"])
        self.embedding_model = EmbeddingModel(cfg["embedding_model"], cfg["embedding_device"])
        self.vectorstore = VectorStore(self.embedding_model, index_dir=cfg["index_dir"])
        self.reranker = Reranker(cfg["reranker_model"]) if cfg["use_reranker"] else None
        self.retriever = Retriever(
            self.vectorstore, self.reranker, k_retrieve=cfg["k_retrieve"], k_final=cfg["k_final"]
        )
        self.generator = Generator(cfg["llm_model"], cfg["llm_base_url"])
        self.evaluator = Evaluator(cfg["llm_base_url"], cfg["llm_model"], cfg["bertscore_model"])

    def build_index(self, paper_ids: List[str]) -> dict:
        """Orchestre load_all -> split -> index. Retourne des stats d'indexation."""
        start = time.time()

        documents = self.loader.load_all(paper_ids)
        chunks = self.chunker.split(documents)
        self.vectorstore.index(chunks)

        stats = {
            "nb_papers": len(paper_ids),
            "nb_chunks": len(chunks),
            "temps_indexation": round(time.time() - start, 2),
        }
        logger.info("indexation terminee: %s", stats)
        return stats

    def query(self, question: str) -> dict:
        """Orchestre retrieve -> rerank -> generate. Retourne le dict du Generator."""
        chunks = self.retriever.retrieve(question)
        return self.generator.generate(question, chunks)

    def evaluate(self, n_queries: int = default_config.EVAL_N_QUERIES) -> dict:
        """Evalue le pipeline sur n_queries questions text-only du benchmark."""
        queries_path = Path(self.config["benchmark_dir"]) / "queries.json"
        answers_path = Path(self.config["benchmark_dir"]) / "answers.json"

        with open(queries_path, encoding="utf-8") as f:
            all_queries = json.load(f)
        with open(answers_path, encoding="utf-8") as f:
            all_answers = json.load(f)

        text_only_ids = [uid for uid, q in all_queries.items() if q["source"] == "text"][:n_queries]

        queries, predictions, references, contexts = [], [], [], []
        for uid in text_only_ids:
            question = all_queries[uid]["query"]
            result = self.query(question)
            queries.append(question)
            predictions.append(result["answer"])
            references.append(all_answers.get(uid, ""))
            contexts.append(result["context_used"])

        return self.evaluator.evaluate_batch(queries, predictions, references, contexts)

    @property
    def is_ready(self) -> bool:
        """True si l'index est charge."""
        return self.vectorstore.is_loaded
