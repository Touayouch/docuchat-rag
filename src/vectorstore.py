import logging
import pickle
from pathlib import Path
from typing import List

import faiss
import numpy as np
from tqdm import tqdm

from src.config import EMBEDDING_BATCH_SIZE
from src.embeddings import EmbeddingModel
from src.ingestion import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStore:
    """Stocke les vecteurs des chunks dans un index FAISS persistant sur disque."""

    def __init__(self, embedding_model: EmbeddingModel, index_dir: str = "data/index"):
        self.embedding_model = embedding_model
        self.index_dir = Path(index_dir)
        self._index = None
        self._chunks: List[DocumentChunk] = []
        self.load_from_disk()

    def index(self, chunks: List[DocumentChunk], show_progress: bool = True) -> None:
        """Encode et indexe tous les chunks. Sauvegarde automatiquement sur disque."""
        if not chunks:
            return

        texts = [c.text for c in chunks]
        batch_starts = list(range(0, len(texts), EMBEDDING_BATCH_SIZE))
        if show_progress:
            batch_starts = tqdm(batch_starts, desc="indexation")

        vectors = []
        for start in batch_starts:
            vectors.extend(self.embedding_model.embed_texts(texts[start:start + EMBEDDING_BATCH_SIZE]))

        vectors = np.array(vectors, dtype="float32")

        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._chunks.extend(chunks)

        self.save_to_disk()
        logger.info("indexation: %d chunk(s) ajoutes, %d au total", len(chunks), self.num_chunks)

    def search(self, query: str, k: int = 10) -> List[DocumentChunk]:
        """Retourne les k chunks les plus similaires a la requete."""
        if self._index is None or self._index.ntotal == 0:
            raise RuntimeError("aucun index disponible, appeler index() avant search()")

        vector = np.array([self.embedding_model.embed_query(query)], dtype="float32")
        scores, indices = self._index.search(vector, min(k, self._index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self._chunks[idx]
            metadata = dict(chunk.metadata)
            metadata["score"] = float(score)
            results.append(DocumentChunk(text=chunk.text, metadata=metadata))
        return results

    def load_from_disk(self) -> bool:
        """Charge l'index depuis disque. Retourne True si succes."""
        index_path = self.index_dir / "faiss.index"
        chunks_path = self.index_dir / "chunks.pkl"
        if not index_path.exists() or not chunks_path.exists():
            return False

        self._index = faiss.read_index(str(index_path))
        with open(chunks_path, "rb") as f:
            self._chunks = pickle.load(f)

        logger.info("index charge depuis %s (%d chunks)", self.index_dir, self.num_chunks)
        return True

    def save_to_disk(self) -> None:
        """Sauvegarde l'index FAISS et les chunks sur disque."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_dir / "faiss.index"))
        with open(self.index_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self._chunks, f)

    @property
    def is_loaded(self) -> bool:
        """True si un index avec au moins un chunk est charge en memoire."""
        return self._index is not None and self._index.ntotal > 0

    @property
    def num_chunks(self) -> int:
        """Nombre de chunks actuellement indexes."""
        return len(self._chunks)
