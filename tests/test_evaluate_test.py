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
