"""Read local extraction batches without invoking a language model."""

import gzip
import json
import re
from pathlib import Path

from nfm424.io import require

LI_PATTERN = re.compile(r"(?<![A-Za-z])Li|lithium", re.I)
WORD_INITIAL = re.compile(r"(?<![a-z])li", re.I | re.ASCII)


def responses(root: Path, stage: str, model: str) -> dict:
    """Return the first requested answer per paper or paper and host.

    Parameters
    ----------
    root : pathlib.Path
        Literature input directory.
    stage : str
        Extraction pass or stacking classification.
    model : str
        Expected model identifier for material extraction.
    """
    records = {}
    path = root / "responses" / f"{stage}.jsonl.gz"
    with gzip.open(require(path), "rt", encoding="utf-8") as stream:
        for line in stream:
            batch = json.loads(line)
            if stage != "stacking" and batch.get("model") != model:
                raise ValueError(f"Unexpected extraction model in {path}. See docs/data_format.md")
            asked = set(batch["ids"])
            for paper in batch["papers"]:
                pid = paper.get("id")
                if pid not in asked:
                    continue
                if stage == "stacking":
                    for item in paper.get("materials") or []:
                        host = item["host_formula"]
                        records.setdefault(
                            (pid, "" if host == "unknown" else host), item["stacking"]
                        )
                else:
                    records.setdefault(pid, paper)
    return records
