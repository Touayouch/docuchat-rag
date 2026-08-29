import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf
from docx import Document

logger = logging.getLogger(__name__)

MIN_PAGE_LENGTH = 20


@dataclass
class DocumentChunk:
    text: str
    metadata: dict


class DocumentLoader:
    """Charge un fichier PDF, Word ou TXT et le transforme en DocumentChunk."""

    def load(self, file_path: str) -> List[DocumentChunk]:
        """Detecte le type de fichier et appelle le bon parser."""
        suffix = Path(file_path).suffix.lower()
        if suffix == ".pdf":
            chunks = self._load_pdf(file_path)
        elif suffix == ".docx":
            chunks = self._load_docx(file_path)
        elif suffix == ".txt":
            chunks = self._load_txt(file_path)
        else:
            raise ValueError(f"format non supporte: {suffix}")

        logger.info("charge %s: %d chunk(s) depuis %s", suffix, len(chunks), file_path)
        return chunks

    def _load_pdf(self, path: str) -> List[DocumentChunk]:
        try:
            doc = pymupdf.open(path)
        except Exception as exc:
            raise RuntimeError(f"impossible de lire le pdf {path}") from exc

        chunks = []
        for i, page in enumerate(doc, start=1):
            text = self._clean_text(page.get_text())
            if len(text) < MIN_PAGE_LENGTH:
                continue
            chunks.append(DocumentChunk(
                text=text,
                metadata={"source": Path(path).name, "page": i, "type": "pdf"},
            ))
        doc.close()
        return chunks

    def _load_docx(self, path: str) -> List[DocumentChunk]:
        try:
            doc = Document(path)
        except Exception as exc:
            raise RuntimeError(f"impossible de lire le docx {path}") from exc

        chunks = []
        for para in doc.paragraphs:
            text = self._clean_text(para.text)
            if not text:
                continue
            chunks.append(DocumentChunk(
                text=text,
                metadata={"source": Path(path).name, "page": None, "type": "docx"},
            ))
        return chunks

    def _load_txt(self, path: str) -> List[DocumentChunk]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
        except OSError as exc:
            raise RuntimeError(f"impossible de lire le fichier {path}") from exc

        text = self._clean_text(raw)
        if not text:
            return []
        return [DocumentChunk(
            text=text,
            metadata={"source": Path(path).name, "page": None, "type": "txt"},
        )]

    def _clean_text(self, text: str) -> str:
        text = "".join(c for c in text if c == "\n" or unicodedata.category(c)[0] != "C")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
