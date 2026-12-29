"""Small, fully synthetic materials, bibliographic records and graph examples."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from nfm424.io import MissingInputError, write_json, write_table
from nfm424.literature import (
    citation,
    descriptors,
    extraction,
    graph,
    groups,
    responses,
    tables,
    vocabulary,
)


def _archive(root, stage, records):
    path = root / "responses" / f"{stage}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


def test_first_requested_record_wins(tmp_path):
    rows = [
        dict(model="example", ids=["p"], papers=[{"id": "unexpected"}, {"id": "p", "x": 1}]),
        dict(model="example", ids=["p"], papers=[{"id": "p", "x": 2}]),
    ]
    _archive(tmp_path, "pass1", rows)
    assert responses.responses(tmp_path, "pass1", "example") == {"p": {"id": "p", "x": 1}}
    with pytest.raises(ValueError, match="Unexpected extraction model"):
        responses.responses(tmp_path, "pass1", "other")
    with pytest.raises(MissingInputError, match=r"stacking.jsonl.gz.*docs/data_format.md"):
        responses.responses(tmp_path, "stacking", "example")


def test_li_screen_and_table_word_start():
    for word in ("2Li", "line", "LI", "metal-lithium"):
        assert responses.WORD_INITIAL.search(word) and responses.LI_PATTERN.search(word)
    assert responses.LI_PATTERN.search("polylithium")
    assert not responses.WORD_INITIAL.search("polylithium")
    assert not responses.LI_PATTERN.search("alkali")


def test_stacking_prefers_composition_over_paper():
    lookup = extraction.nfm_structure({("p", "a"): "O3", ("p", "b"): "P2", ("q", "c"): "P3"})
    assert lookup("p", " B ") == "P2"
    assert lookup("p", "x") == "unknown"
    assert lookup("q", "x") == "P3"


def test_three_extraction_passes(tmp_path):
    idx = pd.DataFrame(
        {"id": ["l", "n"], "doi": ["test-l", "test-n"], "title": ["a", "b"], "year": [2020, 2021]}
    )
    formula = "NaFe0.7Mn0.3O2"
    sodium = {
        "family": "NFM",
        "host_formula": formula,
        "dopants": [{"element": "Ag"}],
        "life": "improved",
    }
    lithium = {"family": "LCO", "host_formula": "LiCoO2", "structure": "layered O3"}
    for stage, pid, material in [
        ("pass1", "n", sodium),
        ("pass2_li", "l", lithium),
        ("stacking", "n", {"host_formula": formula, "stacking": "O3"}),
    ]:
        batch = {"model": "example", "ids": [pid], "papers": [{"id": pid, "materials": [material]}]}
        _archive(tmp_path, stage, [batch])
    write_table(
        pd.DataFrame(columns=["family", "formula"]), tmp_path / "properties/mass_defaults.csv"
    )
    df, _, n, m = extraction.build_table(tmp_path, idx, "example")
    assert (n, m) == (1, 1)
    assert df.id.tolist() == ["l", "n"]
    assert df.dopant.tolist() == ["-", "Ag"] and df.life.tolist() == ["-", "improved"]
    assert df.rate.tolist() == ["-", "not_mentioned"]


def test_host_and_mass_conversion():
    assert extraction.host_ok("NFM", "NaNi0.2Fe0.1Mn0.7O2")
    assert not extraction.host_ok("NFM", "NaNi0.2Mn0.8O2")
    assert not extraction.host_ok("NM", "LiNi0.7Co0.2Mn0.1O2")
    assert extraction.to_mol(0.08, "x", "Mg", None, None, 2) == pytest.approx(4)
    assert extraction.to_mol(0.7, "at%", "Al", "Al2O3", None) == pytest.approx(1.4)
    assert extraction.to_mol(0.7, "at%", "Ti", "Al2O3", None) is None
    assert extraction.to_mol(5, "wt%", "Ti", None, None) is None


def test_tested_doses_are_not_promoted_to_a_single_observation(monkeypatch):
    monkeypatch.setattr(descriptors, "OX", {})
    row = extraction.make_row(
        "p",
        "Li",
        "NM",
        "O3",
        None,
        {"dopants": [{"element": "Zn", "tested": [0.06, 0.02, 0.02], "unit": "x"}]},
        {},
    )
    assert row["dopant_mol_pct"] == "2/6"
    assert row["_dopants"] == [("Zn", "Zn", None)]
    assert "D06" not in descriptors.dopant_desc(row["_dopants"])


def test_ionic_mixture_and_balance():
    x, metal, charge = descriptors.host_sites("NaNi0.25Mn0.75O2", "Na")
    ox = descriptors.balance(metal, charge)
    assert x == 1
    assert sum(metal[k] * v for k, v in ox.items()) == pytest.approx(charge)
    assert descriptors.mixed(2.25) == [(2, 0.75), (3, 0.25)]
    assert descriptors.ion_avg("Fe", 2.5, lambda e, n: None if n == 3 else 1) is None


def test_linear_interpolation_and_nearest():
    df = pd.DataFrame(
        {
            "formula": ["x", "y"],
            "Ni": [0, 1],
            "Mn": [1, 0],
            "Co": [0, 0],
            "Fe": [0, 0],
            "a": [2, 4],
            "c": [12, 16],
            "O_z": [0.2, 0.3],
        }
    )
    interp = descriptors.Anchors(df, "Li-O3")
    cell, how = interp(np.array([0.5, 0.0]))
    assert how == "interpolated"
    np.testing.assert_allclose(cell, [3, 14, 0.25])
    assert interp(np.array([0.1, 0.8]))[1] == "nearest x"


def test_structural_panels_match_metal_fractions_in_any_order(tmp_path, monkeypatch):
    monkeypatch.setattr(descriptors, "E0", {"Li": -1.0, "Na": -2.0})
    anchors = pd.DataFrame(
        {
            "formula": ["LiNi0.7Mn0.2Co0.1O2"],
            "family": ["Li-O3"],
            "Ni": [0.7],
            "Co": [0.1],
            "Mn": [0.2],
            "Fe": [0.0],
            "c": [15.0],
            "O_z": [0.25],
        }
    )
    write_table(anchors, tmp_path / "properties/anchors.csv")
    panels = tables.structural_panels(
        tmp_path, {"NCM811": "LiNi0.7Co0.1Mn0.2O2", "NFM424": "NaNi0.1Fe0.6Mn0.3O2"}
    )
    row = panels["1d"].iloc[0]
    assert row.slab_A + row.gap_A == pytest.approx(5.0)
    assert np.isnan(panels["1d"].iloc[1].gap_A)


def test_count_papers_separately_from_rows():
    d = pd.DataFrame(
        {
            "id": ["a", "a", "b", "c"],
            "year": [2001, 2001, 2002, None],
            "alkali": ["Li"] * 4,
            "dopant": ["Cu", "Cu", "-", "Mg"],
            "_dopants": [[("Cu", "Cu", None)], [("Cu", "Cu", None)], [], [("Mg", "Mg", None)]],
        }
    )
    counts = groups.papers_per_year(d, "Li", 2002)
    assert counts["Li_all"].tolist() == [2]
    assert counts["Li_dop"].tolist() == [1]
    assert groups.dopant_counts(d)["Li"] == {"Cu": 1, "Mg": 1}


def test_one_paper_per_quantity_and_label_filter(tmp_path, monkeypatch):
    d = pd.DataFrame({"id": ["p"], "alkali": ["Li"], "dopant": ["Cu"]})
    terms = ["covalency", "electronegativity", "site term"]
    write_json({"site term": {"cls": "PROPERTY"}}, tmp_path / "graphs/term_labels.json")
    write_json(
        dict(zip(terms, ["SAMPLE_PROPERTY", "SAMPLE_PROPERTY", "SITE"], strict=True)),
        tmp_path / "graphs/property_labels.json",
    )
    monkeypatch.setattr(graph, "explainers", lambda *args: [dict(id="p", node=t) for t in terms])
    result = graph.property_nodes(tmp_path, d, {}, 2)
    assert result.values.tolist() == [["p", "D02"]]
    assert not vocabulary.is_dop_node("undoped sample", ["Cu"])
    assert vocabulary.is_dop_node("Cu2+", ["Cu"])


def test_sankey_counts_both_members_of_a_pair():
    d = pd.DataFrame(
        {
            "id": ["p"],
            "alkali": ["Li"],
            "family": ["LNO"],
            "host_formula": [None],
            "dopant": ["Cu + Ag"],
            "capacity": ["improved"],
            "life": ["not_mentioned"],
            "rate": ["not_improved"],
        }
    )
    result = graph.flows(d, {"ni_bins": [0.4, 0.7], "elements": ["Cu"]})
    assert result.groupby("stage")["count"].sum().to_dict() == {"host": 2, "verdict": 4}
    assert set(result.loc[result.stage == "verdict", "source"]) == {"Cu", "Other"}


def test_reference_precedence_deduplication_and_denominator(tmp_path):
    raw = tmp_path / "citations"
    files = {
        "doped_works": [{"id": "A", "doi": "first", "referenced_works": ["discard"]}],
        "merged_ids": {},
        "additional_works": {"b": {"id": "B", "referenced_works": ["cited"]}},
        "crossref": {"first": {"reference": [{"DOI": "dup"}, {"DOI": "DUP"}]}},
        "additional_crossref": {},
        "cited_works": [{"id": "cited", "doi": "other"}],
        "titles_by_doi": {},
        "additional_titles": {"doi": {}, "oa": {}},
    }
    for key, value in files.items():
        write_json(value, raw / f"{key}.json")
    write_table(
        pd.DataFrame({"key": ["doi:dup", "doi:other"], "cat": ["LLD", "UN"]}), raw / "labels.csv"
    )
    data = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "doi": ["first", "second", "third"],
            "alkali": ["Na"] * 3,
            "dopant": ["Cu", "-", "-"],
            "openalex_id": ["A", "B", "C"],
        }
    )
    stats, papers = citation.summarize(tmp_path, data, data, 1)
    assert stats["c_refs"] == 2 and stats["c_cit"] == 2 and stats["c_norefs"] == 1
    assert stats["c_li_pct"] == 50 and stats["c_un"] == 1
    assert papers.refs_source.iloc[:2].tolist() == ["crossref", "openalex"]
