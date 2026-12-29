"""Command line."""

import sys
from types import SimpleNamespace

import pytest

from nfm424 import cli
from nfm424.io import MissingInputError


@pytest.fixture
def calls(monkeypatch):
    """Replace the three parts by functions that record their arguments."""
    made = []
    for part in cli.PARTS:
        module = SimpleNamespace(run=lambda *paths, part=part: made.append((part, *paths)))
        monkeypatch.setitem(sys.modules, f"nfm424.{part}", module)
    return made


def test_all_runs_the_parts_in_order(calls, tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    cli.main(["all", "--data", str(data), "--out", str(out)])
    assert calls == [(p, data, out, cli.CONFIGS / f"{p}.toml") for p in cli.PARTS]


def test_one_part_with_other_settings(calls, tmp_path):
    options = ["--data", str(tmp_path / "data"), "--out", str(tmp_path / "out")]
    cli.main(["model", *options, "--configs", str(tmp_path)])
    assert [(call[0], call[3]) for call in calls] == [("model", tmp_path / "model.toml")]


def test_output_inside_the_data_folder_is_refused(calls, tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["all", "--data", str(tmp_path), "--out", str(tmp_path / "out")])
    assert "must be separate" in capsys.readouterr().err
    assert calls == []


def test_missing_input_ends_with_a_message(monkeypatch, tmp_path):
    def run(*_):
        raise MissingInputError("input not found: x.csv")

    monkeypatch.setitem(sys.modules, "nfm424.model", SimpleNamespace(run=run))
    with pytest.raises(SystemExit, match=r"nfm424: input not found: x\.csv"):
        cli.main(["model", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "out")])
