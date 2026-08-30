import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf

logger = logging.getLogger(__name__)

MIN_PAGE_LENGTH = 50


@dataclass
class DocumentChunk:
    text: str
    metadata: dict


class PDFLoader:
    """Charge les PDFs du corpus et les transforme en DocumentChunk, un par page."""

    def __init__(self, pdf_dir: str = "data/raw"):
        self.pdf_dir = Path(pdf_dir)

    def load_one(self, paper_id: str) -> List[DocumentChunk]:
        """Parse un PDF, retourne une liste de chunks par page."""
        path = self.pdf_dir / f"{paper_id}.pdf"
        try:
            doc = pymupdf.open(str(path))
        except Exception as exc:
            raise RuntimeError(f"impossible de lire le pdf {path}") from exc

        title = doc.metadata.get("title") or None

        chunks = []
        for i, page in enumerate(doc, start=1):
            text = self._clean_text(page.get_text())
            if len(text) < MIN_PAGE_LENGTH:
                continue
            chunks.append(DocumentChunk(
                text=text,
                metadata={
                    "paper_id": paper_id,
                    "source": f"{paper_id}.pdf",
                    "page": i,
                    "title": title,
                    "categories": [],
                },
            ))
        doc.close()
        return chunks

    def load_all(self, paper_ids: List[str]) -> List[DocumentChunk]:
        """Charge tous les PDFs. Ignore les fichiers manquants."""
        all_chunks = []
        for paper_id in paper_ids:
            path = self.pdf_dir / f"{paper_id}.pdf"
            if not path.exists():
                logger.warning("pdf manquant, ignore: %s", paper_id)
                continue
            all_chunks.extend(self.load_one(paper_id))

        logger.info("charge %d paper(s): %d chunk(s) au total", len(paper_ids), len(all_chunks))
        return all_chunks

    def _clean_text(self, text: str) -> str:
        text = "".join(c for c in text if c == "\n" or unicodedata.category(c)[0] != "C")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
