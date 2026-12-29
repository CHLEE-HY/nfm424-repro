"""Collect missing abstracts from OpenAlex, Semantic Scholar and Crossref, in that order."""

import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from nfm424.io import read_json, read_table, require, write_json, write_table
from nfm424.literature.citation import norm, short

from .runtime import CROSSREF, OPENALEX, SEMANTIC, parser, paths, request

MIN_CHARACTERS = 80
SOURCE_ORDER = ("OpenAlex", "Semantic Scholar", "Crossref")
BATCH_SIZE = {"openalex_id": 100, "doi": 50}
SEMANTIC_BATCH = 500


def reconstruct_abstract(inverted: dict | None) -> str:
    """Reconstruct word order from an OpenAlex inverted index."""
    position = {i: word for word, indices in (inverted or {}).items() for i in indices}
    return " ".join(position[i] for i in sorted(position))


def _openalex(todo: pd.DataFrame, save, fetch) -> None:
    for key, size in BATCH_SIZE.items():
        keys = [k for k in todo[key].dropna().unique() if not re.search("[,|]", k)]
        for i in range(0, len(keys), size):
            query = {
                "filter": key + ":" + "|".join(keys[i : i + size]),
                "per-page": 100,
                "select": "id,doi,abstract_inverted_index",
            }
            for work in fetch(OPENALEX, query).get("results", []):
                text = reconstruct_abstract(work.get("abstract_inverted_index"))
                save("openalex_id", short(work["id"]), text)
                save("doi", norm(work.get("doi")), text)


def _semantic(todo: pd.DataFrame, save, fetch) -> None:
    keys = todo.doi.dropna().unique()
    for i in range(0, len(keys), SEMANTIC_BATCH):
        batch = {"ids": ["DOI:" + d for d in keys[i : i + SEMANTIC_BATCH]]}
        for work in fetch(SEMANTIC, {"fields": "externalIds,abstract"}, batch):
            if work:
                save("doi", norm((work.get("externalIds") or {}).get("DOI")), work.get("abstract"))


def _crossref(todo: pd.DataFrame, save, fetch) -> None:
    for doi in todo.doi.dropna().unique():
        message = fetch(CROSSREF + "/" + quote(doi, safe="/")).get("message", {})
        text = re.sub("<[^>]+>", " ", message.get("abstract") or "")
        save("doi", doi, " ".join(text.split()))


def collect(source: Path, target: Path, skip: list[str]) -> None:
    """Use the corpus eligibility flag and retain the first available abstract.

    Parameters
    ----------
    source, target : Path
        Input and new literature directories.
    skip : list of str
        Services to omit. Each cached query is reused on restart.
    """
    import hashlib
    import json

    cache = target / "queries"
    corpus = pd.read_parquet(
        require(source / "corpus.parquet"),
        columns=["id", "doi", "openalex_id", "title", "year", "has_abstract"],
    )
    corpus = corpus.loc[corpus.has_abstract.eq(True)].copy()
    corpus["doi"] = corpus.doi.map(norm)
    corpus["openalex_id"] = corpus.openalex_id.map(
        lambda x: short(x) if isinstance(x, str) else None
    )
    available = {}
    if (source / "abstracts.csv.gz").exists():
        for r in read_table(source / "abstracts.csv.gz", dtype={"id": str}).itertuples():
            if isinstance(r.abstract, str):
                available[r.id] = (r.source, r.abstract)
    ids = defaultdict(list)
    for row in corpus.itertuples():
        for key in BATCH_SIZE:
            if value := getattr(row, key):
                ids[key, value].append(row.id)

    def fetch(url, params=None, body=None):
        query = json.dumps([url, params, body], sort_keys=True).encode()
        path = cache / (hashlib.sha256(query).hexdigest() + ".json")
        if not path.is_file():
            result = request(url, params, body)
            write_json(result, path)
            time.sleep(1.5 if url == SEMANTIC else 0.25)
        return read_json(path)

    for service, method in zip(SOURCE_ORDER, (_openalex, _semantic, _crossref), strict=True):
        if service in skip:
            continue

        def save(key, value, text, name=service):
            if text and len(text) >= MIN_CHARACTERS:
                for paper in ids.get((key, value), []):
                    available.setdefault(paper, (name, text))

        todo = corpus.loc[~corpus.id.isin(available)]
        if not todo.empty:
            method(todo, save, fetch)
    result = corpus.loc[corpus.id.isin(available)].drop(columns="has_abstract").copy()
    result["source"] = [available[i][0] for i in result.id]
    result["abstract"] = [available[i][1] for i in result.id]
    write_table(result, target / "abstracts.csv.gz")


def main() -> None:
    """Collect abstracts into a separate directory."""
    command = parser(__doc__)
    command.add_argument("--skip", nargs="*", choices=SOURCE_ORDER, default=[])
    args = command.parse_args()
    collect(*paths(args), args.skip)


if __name__ == "__main__":
    main()
