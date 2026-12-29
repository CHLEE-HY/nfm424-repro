"""Build all panel data from raw responses and persist the model inputs."""

from pathlib import Path

import pandas as pd

from nfm424 import layout
from nfm424.io import read_table, require, write_json, write_table
from nfm424.model.samples import Sample, read_samples
from nfm424.model.settings import Settings

from . import citation, descriptors, extraction, graph, groups, learning, tables


def compute(data: Path, out: Path, settings: dict, model_config: Path) -> dict[str, pd.DataFrame]:
    """Build the three literature tables and the data for each figure panel.

    Returns
    -------
    dict
        Frames keyed by panel identifier. A material can contribute several
        element observations, but each paper counts once per element in Fig. 1c.
    """
    root = data / layout.LITERATURE
    summary = settings["summary"]
    cfg = Settings.load(model_config)
    corpus = pd.read_parquet(require(root / "corpus.parquet"), columns=["id"])
    index = read_table(root / "abstracts.csv.gz", dtype={"id": str})
    df, full, first, second = extraction.build_table(root, index, settings["extraction"]["model"])
    features = descriptors.calculate(data, df)
    path = write_table(features, layout.intermediate_path(out, layout.DESCRIPTOR_TABLE))
    rows = read_samples(path)
    rows["year"] = rows.year.astype("Int64")
    rows["dose_missing"] = rows.D06.isna()
    pooled = Sample.prepare(rows, "Li", "Na")
    train = pooled.rows
    write_table(
        train[[*features.columns, "outcome", "dose_missing"]],
        layout.intermediate_path(out, layout.TRAINING_TABLE),
    )

    stats, papers = citation.summarize(root, df, index, summary["min_citations"])
    write_json(stats, layout.intermediate_path(out, "citation_summary.json"))
    write_table(papers, layout.intermediate_path(out, "citing_papers.csv"))
    write_table(tables.ranges(features, summary["percentiles"]), layout.table_path(out, "1"))
    write_table(tables.reference_counts(stats), layout.table_path(out, "S1"))
    write_table(tables.selection(index, full, df, rows, train, first), layout.table_path(out, "S2"))

    graphs = graph.read_graphs(root)
    graph_cfg = settings["graph"]
    pairs = graph.property_nodes(root, rows, graphs, graph_cfg["hops"])
    rank, stability = graph.rank_factors(pairs, graph_cfg)
    write_table(pairs, layout.intermediate_path(out, "paper_factors.csv"))
    write_json(stability, layout.intermediate_path(out, "factor_stability.json"))
    stages = {
        "corpus": len(corpus),
        "pass1": first,
        "pass2": second,
        "rows_all": len(full),
        "rows": len(df),
        "doped": len(rows),
        "train": len(train),
    }
    supply = []
    years = {}
    for alk in ("Li", "Na"):
        subset = rows.loc[rows.alkali.eq(alk)]
        supply.append((alk, subset.id.nunique(), len(subset), train.alkali.eq(alk).sum()))
        years.update(groups.papers_per_year(df, alk, summary["first_year_bin"]))
    elements = pd.DataFrame(groups.dopant_counts(df)).fillna(0).astype(int)
    frames = {
        "1b": pd.DataFrame(years),
        "1c": elements.sort_index().rename_axis("element").reset_index(),
        "2a": pd.DataFrame(stages.items(), columns=["stage", "count"]),
        "2b": pd.DataFrame(supply, columns=["alkali", "papers", "rows", "training"]),
        "3a": graph.flows(train, graph_cfg),
        "3b": graph.examples(root, graphs),
        "3c": rank,
        "S1a": groups.composition(df, "Li", summary),
        "S1b": groups.composition(df, "Na", summary),
        "S4a": groups.label_supply(rows),
    }
    frames.update(tables.structural_panels(root, cfg.hosts))
    frames.update(learning.evaluate(data, rows, pooled, settings["learning"], cfg))
    return frames
