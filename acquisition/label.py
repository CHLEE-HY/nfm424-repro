"""Run one structured Claude extraction stage on locally available abstracts."""

import hashlib
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from nfm424.io import read_table, require
from nfm424.literature.extraction import default_hosts, rows_for
from nfm424.literature.responses import LI_PATTERN, responses

from .runtime import PROJECT, archive, options, parser, paths
from .schemas import PASSES

BATCH_SIZE = 20
RETRY_SIZE = 5
MAX_TRIES = 5
TIMEOUT_SECONDS = 900


def query(model: str, system: str, schema: dict, user: str) -> dict:
    """Request a structured answer with tools disabled and a bounded retry count."""
    cmd = [
        "claude",
        "-p",
        "--model",
        model,
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--system-prompt",
        system,
        "--json-schema",
        json.dumps(schema),
        "--output-format",
        "json",
    ]
    with TemporaryDirectory() as tmp:
        for attempt in range(MAX_TRIES):
            try:
                result = subprocess.run(
                    cmd,
                    input=user,
                    capture_output=True,
                    text=True,
                    timeout=TIMEOUT_SECONDS,
                    cwd=tmp,
                    check=True,
                )
                payload = json.loads(result.stdout)
                if not payload.get("is_error") and isinstance(
                    payload.get("structured_output"), dict
                ):
                    return payload["structured_output"]
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, json.JSONDecodeError):
                if attempt + 1 == MAX_TRIES:
                    raise
            time.sleep(min(30 * 2**attempt, 300))
    raise RuntimeError("The model did not return the requested schema.")


def inputs(source: Path, stage: str, model: str, descriptors: Path | None) -> list[tuple[str, str]]:
    """Construct the ordered ID and text inputs for a single extraction pass."""
    idx = read_table(source / "abstracts.csv.gz", dtype={"id": str}, na_values=[])
    hosts = {}
    if stage == "stacking":
        extracted = responses(source, "pass1", model)
        defaults = default_hosts(source / "properties")
        for pid, record in extracted.items():
            for row in rows_for(pid, record, defaults):
                if row["family"] == "NFM":
                    hosts.setdefault(pid, []).append(row["host_formula"])
    elif stage == "host_perf":
        if descriptors is None:
            raise ValueError("Pass --descriptors for host performance extraction.")
        rows = read_table(descriptors, dtype={"id": str}, na_values=[])
        hosts = rows[rows.alkali == "Na"].groupby("id").host_formula.apply(list).to_dict()
    items = []
    for row in idx.itertuples():
        if stage == "pass2_li" and not LI_PATTERN.search(row.title + " " + row.abstract):
            continue
        if stage in {"stacking", "host_perf"} and row.id not in hosts:
            continue
        text = f"### id: {row.id}\nTitle: {row.title}\nAbstract: "
        if row.id in hosts:
            names = "; ".join(dict.fromkeys(h or "unknown" for h in hosts[row.id]))
            text += "NFM host compositions: " + names + "\nAbstract: "
        items.append((row.id, text + row.abstract))
    return items


def prompt_spec(stage: str, model: str) -> tuple[str, dict, str]:
    """Return the prompt, response schema and batch identifier for this stage.

    The archive uses the first eight hexadecimal digits of the digest of the
    model, instructions and sorted schema to distinguish extraction requests.
    """
    name, schema = PASSES[stage]
    system = require(PROJECT / "prompts" / name).read_text()
    key = hashlib.sha1((model + system + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[
        :8
    ]
    return system, schema, key


def extract(
    source: Path, target: Path, stage: str, descriptors: Path | None, limit: int | None
) -> None:
    """Save responses in input order and retry missing paper IDs in smaller batches."""
    model = options()["extraction"]["model"]
    system, schema, key = prompt_spec(stage, model)
    items = inputs(source, stage, model, descriptors)[:limit]
    cache = target / "batches" / stage
    cache.mkdir(parents=True, exist_ok=True)

    def batches():
        pending = items
        for size in (BATCH_SIZE, RETRY_SIZE):
            if stage == "stacking" and size == RETRY_SIZE:
                break
            missing = []
            for i in range(0, len(pending), size):
                batch = pending[i : i + size]
                ids = [pid for pid, _ in batch]
                text = "\n\n".join(t for _, t in batch)
                path = cache / (
                    hashlib.sha256(f"{key}:{size}:{text}".encode()).hexdigest() + ".json"
                )
                if not path.exists():
                    result = query(model, system, schema, text)
                    temp = path.with_suffix(".partial")
                    temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                    temp.replace(path)
                papers = json.loads(path.read_text())["papers"]
                received = {p["id"] for p in papers}
                missing.extend(row for row in batch if row[0] not in received)
                yield dict(prompt=key, model=model, ids=ids, papers=papers)
            pending = missing

    archive(target / "responses" / f"{stage}.jsonl.gz", batches())


def main() -> None:
    """Choose a prompt and run a full or limited extraction."""
    command = parser(__doc__)
    command.add_argument("stage", choices=PASSES)
    command.add_argument("--descriptors", type=Path)
    command.add_argument("--limit", type=int, help="Maximum number of papers")
    args = command.parse_args()
    if args.limit is not None and args.limit < 1:
        command.error("--limit must be positive")
    extract(*paths(args), args.stage, args.descriptors, args.limit)


if __name__ == "__main__":
    main()
