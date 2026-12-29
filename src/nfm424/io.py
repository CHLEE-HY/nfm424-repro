"""Reading of inputs and writing of results, shared by the three parts."""

import gzip
import json
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd


class MissingInputError(FileNotFoundError):
    """An input file or folder is not where `docs/data_format.md` places it."""


def require(path: Path) -> Path:
    """Return `path` if it exists.

    Parameters
    ----------
    path : Path
        Expected input file or folder.

    Raises
    ------
    MissingInputError
        If nothing exists at `path`; the message names the path.
    """
    if not path.exists():
        raise MissingInputError(f"input not found: {path} (expected files: docs/data_format.md)")
    return path


def check_output(data: Path, out: Path) -> None:
    """Refuse an output folder that lies inside the data folder, or the reverse."""
    data, out = data.resolve(), out.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out):
        raise ValueError(f"the output folder {out} and the data folder {data} must be separate")


def load_config(path: Path) -> dict[str, Any]:
    """Read a TOML configuration file."""
    with require(path).open("rb") as stream:
        return tomllib.load(stream)


def read_table(path: Path, **options: Any) -> pd.DataFrame:
    """Read a CSV file without loss of precision.

    Only empty fields are missing values, so that text such as "NA" is kept.

    Parameters
    ----------
    path : Path
        CSV file in UTF-8.
    **options
        Further arguments of `pandas.read_csv`.
    """
    defaults = {"float_precision": "round_trip", "keep_default_na": False, "na_values": [""]}
    return pd.read_csv(require(path), **(defaults | options))


def write_table(frame: pd.DataFrame, path: Path) -> Path:
    """Write a table as CSV with full precision; missing values become empty fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def read_json(path: Path) -> Any:
    """Read a JSON file; a name ending in `.gz` marks a compressed file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(require(path), "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(content: Any, path: Path) -> Path:
    """Write JSON with sorted keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path
