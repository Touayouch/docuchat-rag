import json
from unittest.mock import patch, MagicMock

import requests

from src.downloader import CorpusDownloader


def make_urls_file(tmp_path, ids):
    urls = {pid: f"https://arxiv.org/pdf/{pid}" for pid in ids}
    path = tmp_path / "pdf_urls.json"
    path.write_text(json.dumps(urls))
    return str(path)


@patch("src.downloader.requests.get")
def test_download_all_downloads_missing_files(mock_get, tmp_path):
    response = MagicMock()
    response.content = b"%PDF-1.4 fake content"
    response.raise_for_status.return_value = None
    mock_get.return_value = response

    urls_path = make_urls_file(tmp_path, ["a1", "a2"])
    output_dir = tmp_path / "raw"

    downloader = CorpusDownloader(urls_path=urls_path, output_dir=str(output_dir), positive_ids=["a1", "a2"])
    stats = downloader.download_all(max_workers=2, delay=0)

    assert stats["downloaded"] == 2
    assert stats["skipped"] == 0
    assert stats["failed"] == 0
    assert (output_dir / "a1.pdf").exists()
    assert (output_dir / "a2.pdf").exists()


@patch("src.downloader.requests.get")
def test_download_all_skips_existing_files(mock_get, tmp_path):
    urls_path = make_urls_file(tmp_path, ["a1"])
    output_dir = tmp_path / "raw"
    output_dir.mkdir(parents=True)
    (output_dir / "a1.pdf").write_bytes(b"already here")

    downloader = CorpusDownloader(urls_path=urls_path, output_dir=str(output_dir), positive_ids=["a1"])
    stats = downloader.download_all(max_workers=1, delay=0)

    assert stats["skipped"] == 1
    assert stats["downloaded"] == 0
    mock_get.assert_not_called()


@patch("src.downloader.requests.get")
def test_download_all_handles_404(mock_get, tmp_path):
    response = MagicMock()
    response.raise_for_status.side_effect = requests.exceptions.HTTPError("404")
    mock_get.return_value = response

    urls_path = make_urls_file(tmp_path, ["missing"])
    output_dir = tmp_path / "raw"

    downloader = CorpusDownloader(urls_path=urls_path, output_dir=str(output_dir), positive_ids=["missing"])
    stats = downloader.download_all(max_workers=1, delay=0)

    assert stats["failed"] == 1
    assert stats["failed_ids"] == ["missing"]
    assert not (output_dir / "missing.pdf").exists()


def test_positive_ids_filter(tmp_path):
    urls_path = make_urls_file(tmp_path, ["a1", "a2", "a3"])
    downloader = CorpusDownloader(urls_path=urls_path, output_dir=str(tmp_path / "raw"), positive_ids=["a2"])

    assert list(downloader.urls.keys()) == ["a2"]
