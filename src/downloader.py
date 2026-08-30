import concurrent.futures
import json
import logging
import time
from pathlib import Path
from typing import List, Optional

import requests

from src.config import DOWNLOAD_DELAY, DOWNLOAD_TIMEOUT, DOWNLOAD_WORKERS

logger = logging.getLogger(__name__)


class CorpusDownloader:
    """Telecharge les PDFs positifs du corpus depuis Arxiv, avec reprise sur interruption."""

    def __init__(
        self,
        urls_path: str = "data/benchmark/pdf_urls.json",
        output_dir: str = "data/raw",
        positive_ids: Optional[List[str]] = None,
    ):
        with open(urls_path, "r", encoding="utf-8") as f:
            all_urls = json.load(f)

        if positive_ids is None:
            self.urls = all_urls
        else:
            wanted = set(positive_ids)
            self.urls = {pid: url for pid, url in all_urls.items() if pid in wanted}

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download_all(self, max_workers: int = DOWNLOAD_WORKERS, delay: float = DOWNLOAD_DELAY) -> dict:
        """Telecharge tous les documents positifs. Reprend les fichiers deja presents."""
        items = list(self.urls.items())
        total = len(items)
        downloaded = 0
        skipped = 0
        failed = 0
        failed_ids = []

        def task(indexed_item):
            index, (paper_id, url) = indexed_item
            dest = self.output_dir / f"{paper_id}.pdf"
            if dest.exists():
                logger.info("[%d/%d] deja present: %s", index + 1, total, paper_id)
                return paper_id, "skipped"

            time.sleep(delay)
            if self._download_one(paper_id, url):
                logger.info("[%d/%d] telecharge %s", index + 1, total, paper_id)
                return paper_id, "downloaded"

            logger.warning("[%d/%d] echec %s", index + 1, total, paper_id)
            return paper_id, "failed"

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for paper_id, status in executor.map(task, enumerate(items)):
                if status == "downloaded":
                    downloaded += 1
                elif status == "skipped":
                    skipped += 1
                else:
                    failed += 1
                    failed_ids.append(paper_id)

        return {
            "downloaded": downloaded,
            "skipped": skipped,
            "failed": failed,
            "failed_ids": failed_ids,
        }

    def _download_one(self, paper_id: str, url: str) -> bool:
        """Telecharge un PDF. Retourne True si succes."""
        dest = self.output_dir / f"{paper_id}.pdf"
        try:
            response = requests.get(url, timeout=DOWNLOAD_TIMEOUT)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            logger.warning("echec telechargement %s: %s", paper_id, exc)
            return False

        dest.write_bytes(response.content)
        return True
