"""Train literature classifiers, screen dopants and generate model panels."""

from pathlib import Path


def run(data: Path, out: Path, config: Path) -> None:
    """Generate Tables S3 and S4, model figures and concentration scores.

    Parameters
    ----------
    data : Path
        Input root with host and dopant properties.
    out : Path
        Output root containing the literature descriptor table.
    config : Path
        Model TOML file. Search concentrations are expressed in mol%.
    """
    from nfm424.io import check_output, write_table
    from nfm424.layout import DESCRIPTOR_TABLE, intermediate_path, table_path

    from .samples import Sample, read_samples
    from .settings import Settings

    check_output(data, out)
    cfg = Settings.load(config)
    rows = read_samples(intermediate_path(out, DESCRIPTOR_TABLE))
    from nfm424.literature.descriptors import load_properties

    from .classifiers import compare
    from .design import RULES, candidates, sodium_host
    from .effects import candidate_effects, dependence, feature_swarm
    from .figures import render
    from .hosts import composition_points, host_scores
    from .outcomes import frequencies, no_gain, single_dopants
    from .screening import score_grid, screen
    from .validation import transfer

    load_properties(data)
    li = Sample.prepare(rows, "Li")
    sodium = Sample.prepare(rows, "Na")
    pooled = Sample.prepare(rows, "Li", "Na")
    host = sodium_host(data, cfg.hosts[cfg.target])
    ions = candidates(rows, host, cfg)
    depth, panels = compare(pooled, cfg)
    predictions, tables = transfer(li, sodium, pooled, depth, cfg)
    panels.update(tables)
    for name in list(panels):
        if name.startswith("table_"):
            number, _, suffix = name.removeprefix("table_").partition("_")
            write_table(panels.pop(name), table_path(out, number, suffix))
    result = screen(li, pooled, ions, host, depth, cfg)
    scores = score_grid(result, cfg)
    write_table(scores, intermediate_path(out, "model_scores.csv"))
    write_table(result.ions.reset_index(), intermediate_path(out, "candidates.csv"))
    write_table(result.effects.reset_index(), intermediate_path(out, "candidate_shap.csv"))
    panels["fig_4a"] = frequencies(rows, result, cfg)
    panels["fig_4b"] = scores.loc[
        scores.mol_pct <= max(cfg.tested_mol_pct), ["mol_pct", "mean_P"]
    ].copy()
    panels["fig_4b"]["tested"] = panels["fig_4b"].mol_pct.isin(cfg.tested_mol_pct)
    panels["fig_4b"]["shaded"] = scores.low_score
    panels["fig_4c"], panels["fig_S7a"] = candidate_effects(result)
    panels["fig_5b"] = host_scores(data, rows, result, cfg)
    panels["fig_5a"] = composition_points(li.rows, panels["fig_5b"], cfg)
    cols = RULES + ["unconstrained", "constrained", "feasible", "selected", "site"]
    conditions = result.ions.sort_values(
        ["feasible", "constrained", "unconstrained"], ascending=False, kind="stable"
    )[cols].reset_index()
    panels["fig_S5a"] = conditions
    panels["fig_S5b"] = conditions[["element", *RULES, "site"]]
    panels["fig_S6a"], panels["fig_S6b"], paired = single_dopants(
        rows, li, predictions, result, cfg
    )
    panels["fig_S8a"] = no_gain(li.rows, result.split)
    panels["fig_S8b"] = dependence(li, result, cfg)
    panels["fig_S9a"] = feature_swarm(li, result, cfg)

    baseline = li.rows.loc[li.rows.element.notna(), "outcome"].mean()
    render(panels, out, cfg, result.split, baseline, paired)
