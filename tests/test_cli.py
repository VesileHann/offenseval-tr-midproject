import importlib.util
import sys
from pathlib import Path

import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_llm_forwards_runs(monkeypatch):
    module = load_script("run_llm")
    calls = {}

    monkeypatch.setattr(module.data, "load", lambda path: {"train": object()})
    monkeypatch.setattr(module.data, "make_splits", lambda train: ("train", "dev"))
    monkeypatch.setattr(module.llm, "run", lambda *args, **kwargs: calls.update(args=args, kwargs=kwargs))
    monkeypatch.setattr(sys, "argv", ["run_llm.py", "--model", "qwen3-8b", "--runs", "2"])
    module.main()
    assert calls["args"][5] == 2
