"""Collect Na-paper reference lists and build a worksheet for citation classification."""

import hashlib
import time
from pathlib import Path
from urllib.parse import quote

from nfm424.io import read_json, read_table, write_json, write_table
from nfm424.literature.citation import norm, references, short

from .runtime import CROSSREF, OPENALEX, parser, paths, request

SELECT = "id,doi,title,referenced_works"
WORK_BATCH = 50


def _cached(root: Path, url: str, params: dict | None = None) -> dict:
    key = hashlib.sha256((url + str(params)).encode()).hexdigest()
    path = root / "queries" / (key + ".json")
    if not path.exists():
        write_json(request(url, params), path)
        time.sleep(0.25)
    return read_json(path)


def _works(root: Path, key: str, identifiers: set[str]) -> list[dict]:
    ids = sorted(i for i in identifiers if i and "|" not in i and "," not in i)
    result = []
    for i in range(0, len(ids), WORK_BATCH):
        params = {
            "filter": key + ":" + "|".join(ids[i : i + WORK_BATCH]),
            "select": "id,doi,title",
            "per-page": WORK_BATCH,
        }
        result.extend(_cached(root, OPENALEX, params).get("results", []))
    return result


def collect(source: Path, target: Path, descriptors: Path) -> None:
    """Retrieve references, resolve merged IDs and prepare unique citation keys.

    Parameters
    ----------
    source, target : Path
        Incoming and new literature directories.
    descriptors : Path
        O3 descriptor table generated for this corpus.
    """
    root = target / "citations"
    index = read_table(source / "abstracts.csv.gz", dtype={"id": str}, na_values=[])
    materials = read_table(descriptors, dtype={"id": str}, na_values=[])
    ids = index.set_index("id").openalex_id.to_dict()
    sodium = materials.loc[materials.alkali.eq("Na")]
    doped, additional, merged = [], {}, {}
    core_refs, extra_refs = {}, {}
    cited_ids, cited_dois = set(), set()
    for pid, rows in sodium.groupby("id"):
        treated = rows.dopant.ne("-").any()
        doi = rows.doi.iloc[0]
        oa = short(ids.get(pid, ""))
        work = {}
        if oa:
            work = _cached(root, OPENALEX + "/" + quote(oa, safe=""), {"select": SELECT})
        if not work and doi:
            work = _cached(
                root, OPENALEX + "/https://doi.org/" + quote(doi, safe="/"), {"select": SELECT}
            )
        if work:
            if treated:
                doped.append(work)
                if oa and oa != short(work["id"]):
                    merged[oa] = short(work["id"])
            else:
                additional[pid] = work
        record = {}
        if doi:
            record = _cached(root, CROSSREF + "/" + quote(doi, safe="/")).get("message", {})
            (core_refs if treated else extra_refs)[doi] = record
        refs = record.get("reference") or []
        if refs:
            cited_dois.update(d for ref in refs if (d := norm(ref.get("DOI"))))
        else:
            cited_ids.update(short(uid) for uid in work.get("referenced_works") or [])
    cited = _works(root, "openalex_id", cited_ids)
    titles = {
        norm(w["doi"]): w.get("title") for w in _works(root, "doi", cited_dois) if w.get("doi")
    }
    for name, value in {
        "doped_works": doped,
        "merged_ids": merged,
        "additional_works": additional,
        "crossref": core_refs,
        "additional_crossref": extra_refs,
        "cited_works": cited,
        "titles_by_doi": titles,
        "additional_titles": {"doi": {}, "oa": {}},
    }.items():
        write_json(value, root / f"{name}.json")
    _, refs = references(target, materials, index)
    keys = refs.drop_duplicates("key")[["key", "title_or_text"]].copy()
    known = source / "citations/labels.csv"
    if known.exists():
        keys = keys.merge(
            read_table(known, na_values=[]), on="key", how="left", validate="one_to_one"
        )
    for column in ("cat", "dopants", "conf"):
        if column not in keys:
            keys[column] = ""
    write_table(keys, root / "classification.csv")


def main() -> None:
    """Collect references for a specified material table."""
    command = parser(__doc__)
    command.add_argument("--descriptors", type=Path, required=True)
    args = command.parse_args()
    collect(*paths(args), args.descriptors)


if __name__ == "__main__":
    main()
