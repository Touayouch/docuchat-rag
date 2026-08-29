import logging
import pickle
from pathlib import Path
from typing import List

import faiss
import numpy as np

from src.embeddings import EmbeddingModel
from src.ingestion import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStore:
    """Stocke les vecteurs des chunks et permet une recherche par similarite."""

    def __init__(self, embedding_model: EmbeddingModel, backend: str = "faiss"):
        if backend not in ("faiss", "chroma"):
            raise ValueError(f"backend non supporte: {backend}")

        self.embedding_model = embedding_model
        self.backend = backend
        self._index = None
        self._chunks: List[DocumentChunk] = []
        self._collection = None

        if backend == "chroma":
            import chromadb
            from src.config import VECTORSTORE_SAVE_PATH

            self._client = chromadb.PersistentClient(path=VECTORSTORE_SAVE_PATH)
            self._collection = self._client.get_or_create_collection("docuchat")

    def index(self, chunks: List[DocumentChunk]) -> None:
        """Encode et indexe tous les chunks."""
        if not chunks:
            return

        if self.backend == "faiss":
            self._index_faiss(chunks)
        else:
            self._index_chroma(chunks)

        logger.info("indexation: %d chunk(s) ajoutes (backend=%s)", len(chunks), self.backend)

    def _index_faiss(self, chunks: List[DocumentChunk]) -> None:
        vectors = np.array(
            self.embedding_model.embed_texts([c.text for c in chunks]),
            dtype="float32",
        )
        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._chunks.extend(chunks)

    def _index_chroma(self, chunks: List[DocumentChunk]) -> None:
        vectors = self.embedding_model.embed_texts([c.text for c in chunks])
        start = self._collection.count()
        self._collection.add(
            ids=[str(start + i) for i in range(len(chunks))],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        self._chunks.extend(chunks)

    def search(self, query: str, k: int = 10) -> List[DocumentChunk]:
        """Retourne les k chunks les plus similaires a la requete."""
        if self.backend == "faiss":
            if self._index is None or self._index.ntotal == 0:
                raise RuntimeError("aucun index disponible, appeler index() avant search()")
            return self._search_faiss(query, k)

        if self._collection.count() == 0:
            raise RuntimeError("aucun index disponible, appeler index() avant search()")
        return self._search_chroma(query, k)

    def _search_faiss(self, query: str, k: int) -> List[DocumentChunk]:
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

    def _search_chroma(self, query: str, k: int) -> List[DocumentChunk]:
        vector = self.embedding_model.embed_query(query)
        result = self._collection.query(query_embeddings=[vector], n_results=k)

        chunks = []
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            meta = dict(metadata)
            meta["score"] = 1 - distance
            chunks.append(DocumentChunk(text=text, metadata=meta))
        return chunks

    def save(self, path: str) -> None:
        """Sauvegarde l'index sur disque (no-op pour Chroma, deja persistant)."""
        if self.backend != "faiss":
            return

        Path(path).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(Path(path) / "index.faiss"))
        with open(Path(path) / "chunks.pkl", "wb") as f:
            pickle.dump(self._chunks, f)
        logger.info("index sauvegarde dans %s", path)

    def load(self, path: str) -> None:
        """Charge un index precedemment sauvegarde (no-op pour Chroma)."""
        if self.backend != "faiss":
            return

        self._index = faiss.read_index(str(Path(path) / "index.faiss"))
        with open(Path(path) / "chunks.pkl", "rb") as f:
            self._chunks = pickle.load(f)
        logger.info("index charge depuis %s", path)

    def clear(self) -> None:
        """Vide le vectorstore."""
        self._chunks = []
        if self.backend == "faiss":
            self._index = None
        else:
            self._client.delete_collection(self._collection.name)
            self._collection = self._client.get_or_create_collection("docuchat")
