"""Exercise collection on synthetic records with all service calls replaced."""

from pathlib import Path

import pandas as pd
import pytest

from nfm424.io import read_table, write_table
from nfm424.literature.responses import responses


@pytest.fixture(autouse=True)
def _acquisition_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))


def test_limit_and_retry_preserve_paper_ids(tmp_path, monkeypatch):
    from acquisition import label

    source, target = tmp_path / "input", tmp_path / "result"
    index = pd.DataFrame(
        {"id": ["0008", "0009"], "title": ["A", "B"], "abstract": ["Example", "Another"]}
    )
    write_table(index, source / "abstracts.csv.gz")
    calls = []

    def fake_query(model, system, schema, text):
        calls.append(text)
        return {"papers": [] if len(calls) == 1 else [{"id": "0008", "materials": []}]}

    monkeypatch.setattr(label, "query", fake_query)
    for _ in range(2):
        label.extract(source, target, "pass1", None, 1)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "0008" in calls[0] and "0009" not in calls[0]
    assert list(responses(target, "pass1", label.options()["extraction"]["model"])) == ["0008"]


def test_abstract_eligibility_and_source_order(tmp_path, monkeypatch):
    from acquisition import collect

    corpus = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "title": ["A", "B", "C", "D"],
            "year": [2012] * 4,
            "doi": ["example/a", "example/b", "example/c", "example/d"],
            "openalex_id": ["W1", "W2", "W3", "W4"],
            "has_abstract": [True, True, True, False],
        }
    )
    corpus.to_parquet(tmp_path / "corpus.parquet")
    original = pd.DataFrame({"id": ["a"], "abstract": ["Already present"], "source": ["local"]})
    write_table(original, tmp_path / "abstracts.csv.gz")
    calls = []

    def fake_request(url, params, body):
        calls.append(url)
        if url == collect.OPENALEX:
            assert "example/d" not in params["filter"]
            work = {"id": "W2", "abstract_inverted_index": {"b": [1], "a" * 80: [0]}}
            return {"results": [work]}
        assert url == collect.SEMANTIC and body == {"ids": ["DOI:example/c"]}
        return [{"externalIds": {"DOI": "example/c"}, "abstract": "text " * 20}]

    monkeypatch.setattr(collect, "request", fake_request)
    monkeypatch.setattr(collect.time, "sleep", lambda t: None)
    for _ in range(2):
        collect.collect(tmp_path, tmp_path / "target", [])
    assert len(calls) == 3
    result = read_table(tmp_path / "target/abstracts.csv.gz")
    assert result.source.tolist() == ["local", "OpenAlex", "Semantic Scholar"]
    assert result.abstract.tolist() == ["Already present", "a" * 80 + " b", "text " * 20]


def test_citation_review_sheet(tmp_path, monkeypatch):
    from acquisition import citations

    index = pd.DataFrame({"id": ["p"], "openalex_id": ["W1"]})
    data = pd.DataFrame({"id": ["p"], "alkali": ["Na"], "dopant": ["Cu"], "doi": ["example/p"]})
    write_table(index, tmp_path / "abstracts.csv.gz")
    write_table(data, tmp_path / "descriptors.csv")

    def response(root, url, params=None):
        if url == citations.OPENALEX:
            return {"results": [{"doi": "ref", "title": "Example reference"}]}
        if url.startswith(citations.OPENALEX):
            return {"id": "W1", "referenced_works": ["W2"]}
        return {"message": {"reference": [{"DOI": "ref"}, {"DOI": "REF"}]}}

    monkeypatch.setattr(citations, "_cached", response)
    out = tmp_path / "new"
    citations.collect(tmp_path, out, tmp_path / "descriptors.csv")
    sheet = read_table(out / "citations/classification.csv")
    assert sheet.key.tolist() == ["doi:ref"]
    assert sheet.title_or_text.tolist() == ["Example reference"]
    assert sheet.cat.isna().all()


def test_graph_labelling_requires_complete_coverage(tmp_path, monkeypatch):
    from acquisition import graphs

    prompt = tmp_path / "rubric.md"
    prompt.write_text("Classify each supplied term.")
    monkeypatch.setattr(graphs, "query", lambda *args: {"labels": []})
    with pytest.raises(ValueError, match="requested terms"):
        graphs.classify(["sample"], prompt, 3)
