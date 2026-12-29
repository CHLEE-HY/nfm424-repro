"""Shared paths, archive formats and bounded retries for optional collection."""

import argparse
import gzip
import json
import os
import time
from collections.abc import Iterable
from pathlib import Path

from nfm424.io import check_output, load_config, require
from nfm424.layout import LITERATURE

PROJECT = Path(__file__).resolve().parents[1]
OPENALEX = "https://api.openalex.org/works"
CROSSREF = "https://api.crossref.org/works"
SEMANTIC = "https://api.semanticscholar.org/graph/v1/paper/batch"
MAX_ATTEMPTS = 5


def parser(description: str) -> argparse.ArgumentParser:
    """Add the source directory and a separate acquisition directory."""
    command = argparse.ArgumentParser(description=description)
    command.add_argument("--data", required=True, type=Path, help="Input data directory")
    command.add_argument("--out", required=True, type=Path, help="Separate collection directory")
    return command


def paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """Separate the incoming release from newly acquired literature files."""
    data, out = args.data.resolve(), args.out.resolve()
    check_output(data, out)
    root = (out / LITERATURE).resolve()
    check_output(data, root)
    root.mkdir(parents=True, exist_ok=True)
    return require(data / LITERATURE), root


def options() -> dict:
    """Read the same extraction and graph settings as the offline stage."""
    return load_config(PROJECT / "configs/literature.toml")


def archive(path: Path, records: Iterable[dict]) -> None:
    """Write a complete gzip JSON-lines archive, publishing it after the last record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def request(url: str, params: dict | None = None, body: dict | None = None) -> dict | list:
    """Request bibliographic metadata and retry transient errors.

    Credentials are read at request time. A missing work gives an empty result.
    """
    import requests

    headers = {"User-Agent": f"NFM424 ({os.environ['NFM424_CONTACT_EMAIL']})"}
    if url.startswith(SEMANTIC) and os.getenv("S2_API_KEY"):
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    if url.startswith(OPENALEX) and os.getenv("OPENALEX_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENALEX_API_KEY"]
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = requests.request(
                "GET" if body is None else "POST",
                url,
                headers=headers,
                params=params,
                json=body,
                timeout=90,
            )
            if response.status_code == 404:
                return {}
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response.json()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == MAX_ATTEMPTS - 1:
                raise
        time.sleep(min(5 * 2**attempt, 120))
    raise RuntimeError("Service unavailable or rate limit reached. Retry later.")
