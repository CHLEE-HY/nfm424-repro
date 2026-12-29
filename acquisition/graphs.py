"""Extract paper-level relations and optionally classify explanatory terms."""

import json
import os
from collections import Counter
from pathlib import Path

from nfm424.io import read_json, read_table, require, write_json
from nfm424.literature.graph import PROC
from nfm424.literature.vocabulary import dop_tokens, explainers, quantities

from .label import query
from .runtime import archive, options, parser, paths

TERM_BATCH = 80
PROPERTY_BATCH = 70
NODE_MODEL = "sonnet"


def classify(terms: list[str], prompt: Path, size: int) -> dict[str, dict]:
    """Classify graph terms with a separately supplied term rubric."""
    system = require(prompt).read_text()
    item = {
        "type": "object",
        "required": ["term", "class"],
        "properties": {
            "term": {"type": "string"},
            "class": {"type": "string"},
            "property": {"type": ["string", "null"]},
        },
    }
    schema = {
        "type": "object",
        "required": ["labels"],
        "properties": {"labels": {"type": "array", "items": item}},
    }
    result = {}
    for i in range(0, len(terms), size):
        batch = terms[i : i + size]
        answer = query(NODE_MODEL, system, schema, json.dumps(batch, ensure_ascii=False))
        labels = {r["term"]: r for r in answer["labels"]}
        if set(labels) != set(batch):
            raise ValueError("The response does not cover the requested terms.")
        result.update(labels)
    return result


def generate(
    source: Path,
    target: Path,
    descriptors: Path,
    term_prompt: Path | None,
    property_prompt: Path | None,
) -> None:
    """Collect directed triples for doped papers and classify candidates in two passes."""
    import hashlib

    from kg_gen import KGGen

    if bool(term_prompt) != bool(property_prompt):
        raise ValueError("Provide both classification rubrics or neither.")
    rows = read_table(descriptors, dtype={"id": str})
    doped = rows[rows.dopant != "-"]
    info = doped.groupby("id").agg(
        alkali=("alkali", "first"),
        dopant=("dopant", lambda x: " + ".join(sorted({t for v in x for t in dop_tokens(v)}))),
    )
    texts = read_table(source / "abstracts.csv.gz", dtype={"id": str}).set_index("id").abstract
    endpoint = KGGen(
        model=os.getenv("KG_MODEL", "openai/claude"),
        api_base=os.environ["KG_API_BASE"],
        api_key=os.environ["KG_API_KEY"],
    )
    root = target / "graphs"
    graphs = {}
    for pid in info.index:
        abstract = texts.loc[pid]
        path = root / "cache" / (hashlib.sha256((pid + abstract).encode()).hexdigest() + ".json")
        if not path.exists():
            graph = endpoint.generate(input_data=abstract)
            write_json(
                dict(
                    id=pid,
                    entities=sorted(graph.entities),
                    relations=sorted(map(list, graph.relations)),
                ),
                path,
            )
        graphs[pid] = read_json(path)
    archive(root / "papers.jsonl.gz", graphs.values())
    if not term_prompt:
        return
    counts = Counter(row["node"] for row in explainers(graphs, info, options()["graph"]["hops"]))
    terms = sorted(counts)
    unknown = classify([t for t in terms if not quantities(t)], term_prompt, TERM_BATCH)
    labels = {
        t: dict(cls=v["class"], prop=v.get("property"), papers=counts[t])
        for t, v in unknown.items()
    }
    write_json(labels, root / "term_labels.json")
    factors = [
        t for t in terms if quantities(t) - PROC or labels.get(t, {}).get("cls") == "PROPERTY"
    ]
    properties = classify(factors, property_prompt, PROPERTY_BATCH)
    write_json({term: v["class"] for term, v in properties.items()}, root / "property_labels.json")


def main() -> None:
    """Extract graphs and optionally supply both term-classification rubrics."""
    command = parser(__doc__)
    command.add_argument("--descriptors", required=True, type=Path)
    command.add_argument("--term-prompt", type=Path)
    command.add_argument("--property-prompt", type=Path)
    args = command.parse_args()
    generate(*paths(args), args.descriptors, args.term_prompt, args.property_prompt)


if __name__ == "__main__":
    main()
