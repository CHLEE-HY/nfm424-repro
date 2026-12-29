# Optional data acquisition

Collection and labelling contact external services and can incur usage charges. The materials step runs locally. The offline `nfm424` commands use the archived data. Run acquisition only with permission to submit the text to the selected service. A new request can return different evidence, labels and coverage.

## Setup

Run from the repository root after installing the package. The metadata commands additionally require `requests`. Set `NFM424_CONTACT_EMAIL` for the service contact and supply `OPENALEX_API_KEY` and `S2_API_KEY` through the environment as needed. Structured extraction uses the locally authenticated Claude CLI with tools turned off. Graph generation requires `kg-gen` and a compatible endpoint configured through `KG_API_BASE`, `KG_API_KEY` and `KG_MODEL`. The graph stage used Claude Sonnet. Keep credentials outside the repository.

Export `DATA` as an input directory containing `literature/`, `NEW` to a separate acquisition directory and `RESULTS` to a separate results directory. The formats are described in [the data dictionary](../docs/data_format.md). Collection and labelling read from `DATA` and write below `NEW/literature/`. For successive stages, assemble a new input directory with the desired files before continuing. Existing inputs stay unchanged. Each stage reads the source specified for that invocation.

## Collection and extraction

```sh
python -m acquisition.collect --data "$DATA" --out "$NEW"
python -m acquisition.label pass1 --data "$DATA" --out "$NEW" --limit 20
python -m acquisition.label pass2_li --data "$DATA" --out "$NEW"
python -m acquisition.label stacking --data "$DATA" --out "$NEW"
python -m acquisition.materials --data "$DATA" --out "$RESULTS"
python -m acquisition.label host_perf --data "$DATA" --out "$NEW" \
  --descriptors "$RESULTS/intermediate/descriptors.csv"
```

Collection starts from the eligible records in the corpus index (`has_abstract`). It preserves available text, then tries OpenAlex, Semantic Scholar and Crossref for missing abstracts. Query responses are cached for restarts. The first extraction command illustrates a limited run. Omit `--limit` for the full cohort. Stacking needs the initial pass. The materials step needs the abstracts, the pass1, pass2_li and stacking archives and the five property tables. It writes the O3 descriptor table to `RESULTS/intermediate/descriptors.csv` for the supplementary host-performance, graph and citation steps. An existing literature run on the same corpus can also supply this table. See [the four prompts](../prompts/README.md) for response schemas.

### Reading the optional host-performance archive

Select the batches for the supplied instructions before taking the first response per paper. This archive can contain several prompt identifiers. None of these batches enter the figures, tables or model fitting.

```python
import gzip
import json
import os
from pathlib import Path

from acquisition.label import prompt_spec
from acquisition.runtime import options

model = options()["extraction"]["model"]
_, _, key = prompt_spec("host_perf", model)
archive = Path(os.environ["DATA"]) / "literature/responses/host_perf.jsonl.gz"
papers = {}
with gzip.open(archive, "rt", encoding="utf-8") as stream:
    for batch in map(json.loads, stream):
        if batch["model"] == model and batch["prompt"] == key:
            for paper in batch["papers"]:
                if paper["id"] in batch["ids"]:
                    papers.setdefault(paper["id"], paper["values"])
```

## Graphs and citations

```sh
python -m acquisition.graphs --data "$DATA" --out "$NEW" \
  --descriptors "$RESULTS/intermediate/descriptors.csv"
python -m acquisition.citations --data "$DATA" --out "$NEW" \
  --descriptors "$RESULTS/intermediate/descriptors.csv"
```

Graph generation stores one set of relation triples per paper. Classification is a separate operation. To classify new terms, provide `--term-prompt` and `--property-prompt` with local classification rubrics. These rubrics are separate from the four extraction prompts and are not included. Both must request one class per supplied term. The first separates property candidates (`PROPERTY`) from other nodes. The second separates material properties (`SAMPLE_PROPERTY`) from results, sites, test conditions and vague terms. Supply the example paths in `graphs/examples.csv` for the new corpus.

Citation collection resolves work identifiers and DOI references, then writes `citations/classification.csv`. Review uncategorized references and save the completed `key, cat, dopants, conf` columns as `citations/labels.csv`. The offline analysis uses the supplied classifications.
