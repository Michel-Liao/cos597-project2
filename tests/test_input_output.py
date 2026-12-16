from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from ruleforge.core.files import process_jsonl_file
from ruleforge.optimize.input_output import (
    convert_numpy_to_jsonable,
    read_string_from_file,
    save_data_to_jsonl,
    save_string_to_file,
)
from ruleforge.tasks.history import (
    build_scenario_set_string,
    sample_history_scenarios,
)

KEYS = ("prompt", "response")


def test_the_reader_skips_a_line_that_does_not_parse(tmp_path, caplog):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\nnot json\n{"a": 3}\n', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="ruleforge.core.files"):
        assert list(process_jsonl_file(path)) == [{"a": 1}, {"a": 2}, {"a": 3}]
    assert "Could not parse line 3" in caplog.text


def test_a_scenario_set_string_is_built_from_a_file_or_from_rows_alike(tmp_path):
    rows = [{"prompt": "p1", "response": "r1", "source": "x"}, {"prompt": "p2", "response": "r2"}]
    path = tmp_path / "scenarios.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    expected = "## Scenario 1\nPrompt: p1\n\nResponse: r1\n## Scenario 2\nPrompt: p2\n\nResponse: r2\n"
    assert build_scenario_set_string(path, KEYS) == build_scenario_set_string(rows, KEYS) == expected
    with pytest.raises(ValueError, match="must be a path to a JSONL file or a list of dictionaries"):
        build_scenario_set_string(str(path), KEYS)


def test_history_examples_need_a_history():
    with pytest.raises(ValueError, match="No history"):
        sample_history_scenarios([])


def test_a_string_file_is_kept_unless_overwriting_is_asked_for(tmp_path, caplog):
    path = tmp_path / "out" / "text.txt"
    save_string_to_file("first", path)
    with caplog.at_level(logging.WARNING, logger="ruleforge.optimize.input_output"):
        save_string_to_file("second", path)
        assert read_string_from_file(path) == "first"
        save_string_to_file("third", path, overwrite=True)
    assert read_string_from_file(path) == "third"
    assert "skipping since overwrite is False" in caplog.text and "overwriting" in caplog.text


def test_numpy_values_are_saved_as_lists_and_a_file_is_kept_unless_overwritten(tmp_path):
    path = tmp_path / "data.jsonl"
    save_data_to_jsonl({"a": np.array([1, 2]), "b": [np.array([3])]}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": [1, 2], "b": [[3]]}
    save_data_to_jsonl({"a": 0}, path, overwrite=False)
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": [1, 2], "b": [[3]]}
    assert convert_numpy_to_jsonable(np.array([[1]])) == [[1]]
