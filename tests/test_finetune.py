import numpy as np
import pandas as pd

from offenseval_tr.finetune import _fold_indices, record, save_run


def test_folds_cover_every_row_once_and_stay_stratified():
    y = np.array(["OFF"] * 20 + ["NOT"] * 80)
    folds = _fold_indices(y, n_splits=5, seed=42)
    assert len(folds) == 5
    covered = np.concatenate([va for _, va in folds])
    assert sorted(covered.tolist()) == list(range(len(y)))
    for train_idx, valid_idx in folds:
        assert len(valid_idx) == 20
        assert set(y[train_idx]) == {"OFF", "NOT"}
    again = _fold_indices(y, n_splits=5, seed=42)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, again))


def test_record_uses_selected_threshold():
    dev = pd.DataFrame({"id": ["1", "2", "3", "4"],
                        "label": ["OFF", "NOT", "OFF", "NOT"]})
    p = np.array([0.9, 0.1, 0.6, 0.4])
    fixed = record("berturk", 750, 1, dev, p, threshold=0.5)
    assert fixed["threshold"] == 0.5
    assert fixed["threshold_method"] == "fixed"
    assert fixed["dev_macro_f1"] == 1.0

    cv = record("berturk", 750, 1, dev, p, threshold=0.05,
                threshold_method="cv", cv_macro_f1=0.8)
    assert cv["threshold_method"] == "cv"
    assert cv["cv_macro_f1"] == 0.8
    assert cv["dev_macro_f1"] < fixed["dev_macro_f1"]


def test_threshold_ties_are_not_offensive(tmp_path):
    frame = pd.DataFrame({"id": ["1", "2"], "label": ["NOT", "OFF"]})
    scores = np.array([0.6, 0.61])
    rec = record("berturk", 750, 1, frame, scores, threshold=0.6, threshold_method="cv")
    assert rec["dev_macro_f1"] == 1.0
    save_run(tmp_path, rec, frame, scores, frame, scores)
    for split in ("dev", "test"):
        saved = pd.read_csv(tmp_path / f"n750_run1_{split}_scores.csv")
        assert saved.pred.tolist() == ["NOT", "OFF"]
