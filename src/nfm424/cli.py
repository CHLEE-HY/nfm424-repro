"""Command line interface: compute the tables and the figure data of the paper."""

import argparse
import importlib
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from nfm424.io import MissingInputError, check_output

PARTS = ("literature", "model", "experiment")  # the model part reads tables of the literature part
CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def run_part(part: str, data: Path, out: Path, configs: Path) -> None:
    """Import one part and run it with `<configs>/<part>.toml`."""
    start = time.perf_counter()
    print(f"[{part}] started", flush=True)
    importlib.import_module(f"nfm424.{part}").run(data, out, configs / f"{part}.toml")
    print(f"[{part}] finished in {time.perf_counter() - start:.0f} s", flush=True)


def main(arguments: Sequence[str] | None = None) -> None:
    """Parse the command line and run the chosen parts."""
    parser = argparse.ArgumentParser(prog="nfm424", description=__doc__)
    parser.add_argument("part", choices=(*PARTS, "all"), help="part of the analysis")
    parser.add_argument("--data", type=Path, required=True, help="folder with the input data")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    parser.add_argument("--configs", type=Path, default=CONFIGS, help="folder with the settings")
    options = parser.parse_args(arguments)
    data, out = options.data.resolve(), options.out.resolve()
    try:
        check_output(data, out)
    except ValueError as error:
        parser.error(str(error))
    try:
        for part in PARTS if options.part == "all" else (options.part,):
            run_part(part, data, out, options.configs)
    except MissingInputError as error:
        sys.exit(f"nfm424: {error}")
