import logging
from typing import List

import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingModel:
    """Encode des textes en vecteurs denses via un modele SentenceTransformers."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "auto"):
        if device == "auto":
            device = self._detect_device()
        logger.info("chargement du modele d'embedding %s sur %s", model_name, device)
        self.model = SentenceTransformer(model_name, device=device)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Encode une liste de textes en vecteurs normalises."""
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Encode une requete utilisateur, prefixee pour bge-m3."""
        embedding = self.model.encode(
            QUERY_PREFIX + query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    @staticmethod
    def _detect_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
