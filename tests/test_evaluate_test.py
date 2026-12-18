import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_test.py"
    spec = importlib.util.spec_from_file_location("evaluate_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_score_csv_is_aligned_to_test_ids(tmp_path):
    path = tmp_path / "scores.csv"
    pd.DataFrame({"id": ["3", "1", "2"], "score": [0.3, 0.1, 0.2]}).to_csv(path, index=False)
    out = _module()._read_scores(path, ["1", "2", "3"])
    assert out.id.tolist() == ["1", "2", "3"]
    assert out.score.tolist() == [0.1, 0.2, 0.3]


def test_mean_run_ci_is_tight_for_perfect_predictions():
    y = np.array([True, False] * 500)
    runs = [y.copy(), y.copy(), y.copy()]
    lo, hi = _module()._runs_ci(y, runs, n=200)
    assert lo == hi == 1.0


def test_invalid_score_files_fail(tmp_path):
    import pytest

    path = tmp_path / "bad.csv"
    for ids, value in [(["1", "1"], 1), (["1", "3"], 1), (["1", "2"], np.inf)]:
        pd.DataFrame({"id": ids, "score": [0, value]}).to_csv(path, index=False)
        with pytest.raises(ValueError):
            _module()._read_scores(path, ["1", "2"])


def test_reject_missing_run_and_threshold_drift(tmp_path):
    import json
    import pytest

    mod = _module()
    mod.ROOT = str(tmp_path)
    folder = tmp_path / "llm" / "model"
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="incomplete"):
        mod._load_runs("model", ["1"], "v2")
    for k in range(1, 4):
        stem = folder / f"fewshot_v2_run{k}"
        rec = dict(model="model", run=k, scoring="v2", threshold=0.2, mode="fewshot")
        stem.with_suffix(".json").write_text(json.dumps(rec))
        (folder / (stem.name + "_test_scores.csv")).write_text("id,score,pred\n1,0.2,NOT\n")
        metadata = folder / (stem.name + "_test_scores.json")
        metadata.write_text(json.dumps(dict(rec, n_test=1)))
    assert len(mod._load_runs("model", ["1"], "v2")) == 3
    metadata.write_text(json.dumps(dict(rec, n_test=1, threshold=0.1)))
    with pytest.raises(ValueError, match="mismatched"):
        mod._load_runs("model", ["1"], "v2")
