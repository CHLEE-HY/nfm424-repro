"""Literature extraction, O3 descriptors and paper-level analyses."""

from pathlib import Path


def run(data: Path, out: Path, config: Path) -> None:
    """Create the literature tables, model inputs and quantitative figures.

    Parameters
    ----------
    data : Path
        Release root containing literature inputs.
    out : Path
        Output root separate from the release.
    config : Path
        Literature TOML file beside model.toml. The two stages share settings
        for classification, bootstrap intervals and the dose grid in mol%.
    """
    from nfm424.io import check_output, load_config, require

    from .analysis import compute
    from .panels import render

    check_output(data, out)
    settings = load_config(config)
    frames = compute(data, out, settings, require(config.with_name("model.toml")))
    render(frames, out, settings["graph"]["elements"])
