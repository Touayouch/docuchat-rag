import logging
from typing import List

import requests

from src.ingestion import DocumentChunk

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are a scientific research assistant.
Answer the question based ONLY on the context provided below.
If the answer is not in the context, say:
"I cannot find this information in the provided documents."
Do not fabricate any information.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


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
            f"[Source: {chunk.metadata.get('paper_id')}, Page: {chunk.metadata.get('page')}]\n{chunk.text}"
            for chunk in chunks
        )
        return PROMPT_TEMPLATE.format(context=context, question=query)

    def _extract_sources(self, chunks: List[DocumentChunk]) -> List[dict]:
        seen = set()
        sources = []
        for chunk in chunks:
            paper_id = chunk.metadata.get("paper_id")
            page = chunk.metadata.get("page")
            key = (paper_id, page)
            if key in seen:
                continue
            seen.add(key)
            sources.append({"paper_id": paper_id, "page": page})
        return sources
