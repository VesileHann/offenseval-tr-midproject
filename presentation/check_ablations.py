"""Check the two prompting comparisons from saved scores, with runs held fixed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from offenseval_tr import data, metrics


root = Path("results")
corpus = data.load()
train, dev = data.make_splits(corpus["train"])
test = corpus["test"]


def scores(stem, split, frame, column="score"):
    rows = pd.read_csv(f"{stem}_{split}_scores.csv", dtype={"id": str}).set_index("id")
    assert rows.index.is_unique and set(rows.index) == set(frame.id)
    rows = rows.loc[frame.id]
    if "label" in rows:
        np.testing.assert_array_equal(frame.label, rows.label)
    assert np.isfinite(rows[column]).all()
    return rows[column].to_numpy()


def compare(name, frame, before, after):
    y = (frame.label == "OFF").to_numpy()
    gap, _, _, ci = metrics.paired_bootstrap_runs(y, after, before, n=10_000, seed=42)
    a, b = [np.array([metrics.macro_f1(y, p) for p in group]) for group in (before, after)]
    fixed = np.sum((np.array(before) != y) & (np.array(after) == y))
    lost = np.sum((np.array(before) == y) & (np.array(after) != y))
    print(name, f"{a.mean():.6f} → {b.mean():.6f}, gap {gap:+.6f}, 95% CI {ci}")
    print("Run gaps", b - a, "corrected", fixed, "introduced", lost, flush=True)
    return gap, ci, fixed + lost


languages = {"tr": [], "en": []}
for k in range(1, 4):
    sample = data.subset(train, 750, k)
    ids = [i for j, label in enumerate(("OFF", "NOT"))
           for i in sample[sample.label == label].sample(4, random_state=42 + 100*k + j).id]
    cal = sample[~sample.id.isin(ids)]
    for lang, tag in (("tr", ""), ("en", "_en")):
        stem = root / f"matched/gemma-2-9b/fewshot_v3{tag}_run{k}"
        cutoff, _ = metrics.best_threshold(cal.label, scores(stem, "cal", cal, "initial_score"))
        languages[lang].append(scores(stem, "dev", dev, "initial_score") > cutoff)
gap, ci, changed = compare("English minus Turkish", dev, languages["tr"], languages["en"])
reference = json.loads((root / "matched/summary.json").read_text())["comparisons"]["en_first_minus_tr_first"]
np.testing.assert_allclose([gap, *ci], [reference["gap"], *reference["tweet_ci95"]])
assert changed == reference["changed"]

for model, reference in json.loads((root / "tau0_test_check.json").read_text()).items():
    default, calibrated = [], []
    for k in range(1, 4):
        stem = root / f"llm/{model}/fewshot_v2_run{k}"
        cutoff = json.loads(stem.with_suffix(".json").read_text())["threshold"]
        raw = scores(stem, "test", test)
        default.append(raw > 0)
        calibrated.append(raw > cutoff)
        saved = reference["runs"][k-1]
        for pred, key in [(default[-1], "macro_f1_tau0"), (calibrated[-1], "macro_f1_calibrated")]:
            np.testing.assert_allclose(metrics.macro_f1(test.label, pred), saved[key])
    compare(model, test, default, calibrated)
