"""Reading and writing of tables, JSON and settings."""

import gzip

import numpy as np
import pandas as pd
import pytest

from nfm424 import io


def test_missing_input_names_the_path_and_the_documentation(tmp_path):
    with pytest.raises(io.MissingInputError, match=r"nothing\.csv .*docs/data_format\.md"):
        io.read_table(tmp_path / "nothing.csv")


def test_table_keeps_every_digit_and_text_that_looks_missing(tmp_path):
    values = np.random.default_rng(0).random(500) * 10.0 ** np.arange(-250, 250)
    frame = pd.DataFrame({"value": values, "text": "NA"})
    frame.loc[3, "value"] = np.nan
    frame.loc[4, "text"] = None
    path = io.write_table(frame, tmp_path / "new" / "table.csv")
    result = io.read_table(path)
    pd.testing.assert_frame_equal(result, frame, check_exact=True)
    assert b"\r" not in path.read_bytes()


def test_json_is_sorted_and_may_be_compressed(tmp_path):
    path = io.write_json({"b": [1, 2], "a": "Å"}, tmp_path / "x.json")
    assert path.read_text(encoding="utf-8").index('"a"') < path.read_text().index('"b"')
    compressed = tmp_path / "x.json.gz"
    compressed.write_bytes(gzip.compress(path.read_bytes()))
    assert io.read_json(compressed) == io.read_json(path) == {"a": "Å", "b": [1, 2]}


def test_config(tmp_path):
    path = tmp_path / "model.toml"
    path.write_text("[pso]\nparticles = 3\n")
    assert io.load_config(path) == {"pso": {"particles": 3}}


@pytest.mark.parametrize(("data", "out"), [("a", "a"), ("a", "a/out"), ("a/data", "a")])
def test_nested_data_and_output_folders_are_refused(tmp_path, data, out):
    with pytest.raises(ValueError, match="must be separate"):
        io.check_output(tmp_path / data, tmp_path / out)
