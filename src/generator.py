import logging
from typing import List

import requests

from src.ingestion import DocumentChunk

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """Tu es un assistant expert en analyse de documents.
Reponds a la question en te basant UNIQUEMENT sur le
contexte fourni ci-dessous.
Si la reponse n'est pas dans le contexte, reponds :
"Je ne trouve pas cette information dans les documents
fournis."
Ne fabrique aucune information.

CONTEXTE :
{context}

QUESTION : {question}

REPONSE :"""


class Generator:
    """Construit le prompt a partir des chunks recuperes et appelle le LLM via Ollama."""

    def __init__(self, model_name: str = "mistral", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def generate(self, query: str, chunks: List[DocumentChunk]) -> dict:
        """Retourne un dict {"answer", "sources", "context_used"}."""
        prompt = self._build_prompt(query, chunks)

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=60,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"impossible de contacter Ollama sur {self.base_url}") from exc

        answer = response.json().get("response", "").strip()
        logger.info("generation terminee (%d caracteres)", len(answer))

        return {
            "answer": answer,
            "sources": self._extract_sources(chunks),
            "context_used": [chunk.text for chunk in chunks],
        }

    def _build_prompt(self, query: str, chunks: List[DocumentChunk]) -> str:
        context = "\n\n".join(
            f"[Source: {chunk.metadata.get('source')}, Page: {chunk.metadata.get('page')}]\n{chunk.text}"
            for chunk in chunks
        )
        return PROMPT_TEMPLATE.format(context=context, question=query)

    def _extract_sources(self, chunks: List[DocumentChunk]) -> List[dict]:
        seen = set()
        sources = []
        for chunk in chunks:
            source = chunk.metadata.get("source")
            page = chunk.metadata.get("page")
            key = (source, page)
            if key in seen:
                continue
            seen.add(key)
            sources.append({"source": source, "page": page})
        return sources
