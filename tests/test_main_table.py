import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "main_table.py"
    spec = importlib.util.spec_from_file_location("main_table", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_matches_allows_float_noise_and_catches_real_differences():
    matches = _module().matches
    assert matches({"a": [1.0, 2.5], "b": {"c": True}}, {"a": [1.0 + 1e-12, 2.5], "b": {"c": True}})
    assert not matches({"a": [1.0]}, {"a": [1.1]})
    assert not matches({"a": [1.0]}, {"a": [1.0, 2.0]})
    assert not matches({"a": True}, {"a": 1})
    assert not matches({"a": 1.0}, {"b": 1.0})
