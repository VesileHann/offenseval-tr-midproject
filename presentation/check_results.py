"""Rebuild the talk's test table and paired development audit from the repository root."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

from offenseval_tr import baselines, data, metrics


def predictions(stem, frame, split, cutoff):
    table = pd.read_csv(f"{stem}_{split}_scores.csv", dtype={"id": str}).set_index("id")
    assert table.index.is_unique and set(table.index) == set(frame.id), stem
    table = table.loc[frame.id]
    if "label" in table:
        np.testing.assert_array_equal(table.label, frame.label)
    assert np.isfinite(table.score).all()
    pred = table.score > cutoff
    np.testing.assert_array_equal(np.where(pred, "OFF", "NOT"), table.pred)
    return pred.to_numpy()


def summarize(frame, runs):
    values = [f1_score(frame.label == "OFF", pred, average="macro") for pred in runs]
    return np.mean(values), np.std(values, ddof=1)




root = Path("results")
results = json.loads((root / "test_summary.json").read_text())
groups = results["groups"]
corpus = data.load()
train, dev = data.make_splits(corpus["train"])
test = corpus["test"]
baseline, encoder = [], []
for k in range(1, 11):
    sample = data.subset(train, 750, k)
    predict = baselines.tfidf_lr(sample.text, sample.label)
    baseline.append(predict(test.text))
    stem = root / f"finetune/berturk/n750_run{k}"
    threshold = json.loads(stem.with_suffix(".json").read_text())["threshold"]
    encoder.append(predictions(stem, test, "test", threshold))
    predictions(stem, dev, "dev", threshold)
    if k == 1:
        saved = pd.read_csv(f"{stem}_dev_scores.csv", dtype={"id": str})
        paired = dev.assign(lr=predict(dev.text)).merge(saved, on=["id", "label"], validate="1:1")
        assert len(paired) == len(dev)
        print(pd.crosstab([paired.label, paired.lr], paired.pred))
        errors = paired[paired.pred != paired.label].sample(36, random_state=42)
        categories = {
            "False positive · politics or religion": "13788 34166 10988 33354 42396 44778 15628 32079 28125 20065 41296 32310",
            "False positive · criticism": "28211 25379 34327 35583 10763",
            "False positive · emotion or death": "36295 17311 22962",
            "False negative · personal remark": "10583 26025 35653 26776 21056 31597 37022",
            "False negative · politics or identity": "17993 45958 44183 10438 18840",
            "False negative · explicit or masked abuse": "40904 11430 40415",
            "False negative · ambiguous story": "15953",
        }
        # Content judgments are fixed annotations, not inferred from model outputs.
        annotations = {i: name for name, ids in categories.items() for i in ids.split()}
        assert set(annotations) == set(errors.id)
        errors["category"] = errors.id.map(annotations)
        archived = pd.read_csv("results/errors/berturk750_run1_sample36.csv", dtype={"id": str}).set_index("id")
        assert archived.index.is_unique and set(archived.index) == set(errors.id)
        archived = archived.loc[errors.id]
        np.testing.assert_array_equal(archived.label, errors.label)
        np.testing.assert_array_equal(archived.berturk_pred, errors.pred)
        np.testing.assert_array_equal(archived.berturk_score, errors.score)
        np.testing.assert_array_equal(archived.category, errors.category)
        assert (errors.category.str.startswith("False negative") == (errors.label == "OFF")).all()
        print(errors.groupby(["category", errors.lr != errors.label]).size().unstack(fill_value=0))


scores = [f1_score(test.label, pred, average="macro") for pred in baseline]
expected = json.loads((root / "baseline/test_curve.json").read_text())["curve"]["750"]
np.testing.assert_allclose(scores, expected)
gap, lower, _, interval = metrics.paired_bootstrap_runs(test.label, encoder, baseline)
print("TF-IDF paired gap 95% interval", interval)
print("System | Runs | Macro-F1 ± SD | BERTurk gap | Lower bound")
print(f"TF-IDF + LR | 10 | {np.mean(scores):.3f} ± {np.std(scores, ddof=1):.3f} | {gap:+.3f} | {lower:+.3f}")
mean, sd = summarize(test, encoder)
np.testing.assert_allclose([mean, sd], [groups["berturk_750"][key] for key in ("mean", "sd")])
print(f"BERTurk | 10 | {mean:.3f} ± {sd:.3f} | reference | —")
for model in ("qwen3-8b", "gemma-2-9b"):
    runs = []
    for k in range(1, 4):
        stem = root / f"llm/{model}/fewshot_v2_run{k}"
        cutoff = json.loads(stem.with_suffix(".json").read_text())["threshold"]
        runs.append(predictions(stem, test, "test", cutoff))
    mean, sd = summarize(test, runs)
    gap, lower, _, _ = metrics.paired_bootstrap_runs(test.label, encoder, runs)
    name = f"{model}_fewshot_v2"
    comp = results["comparisons"][f"berturk_750_vs_{name}"]
    np.testing.assert_allclose([mean, sd, gap, lower], [
        groups[name]["mean"], groups[name]["sd"], comp["gap"], comp["one_sided_lower_95"]
    ])
    print(f"{model} | 3 | {mean:.3f} ± {sd:.3f} | {gap:+.3f} | {lower:+.3f}")

print("Supplementary fixed-cutoff BERTurk test results (post hoc)")
for n, count in [(250, 10), (750, 10), (2000, 10), (6000, 3), (30000, 3)]:
    runs = []
    for k in range(1, count + 1):
        stem = root / f"finetune/berturk/n{n}_run{k}"
        table = pd.read_csv(f"{stem}_test_scores.csv", dtype={"id": str}).set_index("id")
        assert table.index.is_unique and set(table.index) == set(test.id)
        assert np.isfinite(table.score).all()
        runs.append(table.loc[test.id, "score"].to_numpy() > 0.5)
    mean, sd = summarize(test, runs)
    print(f"{n:,} | {mean:.3f} ± {sd:.3f}")
