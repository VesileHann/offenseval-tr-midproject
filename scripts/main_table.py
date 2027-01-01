#!/usr/bin/env python
"""Reproduce the paper's main results table (frozen test set) in one command.

    uv run python scripts/main_table.py

The script re-runs scripts/evaluate_test.py on the archived test predictions
(it downloads the official OffensEval-TR zip if needed and checks its hash),
writes the summary to a temporary file, checks it against
results/test_summary.json (floats within 1e-9), refits the 750-label TF-IDF
baseline on the same ten subsets, and prints one Markdown row per system:
mean ± SD over runs, the gap to BERTurk-750 (BERTurk minus system) and the
one-sided 95% paired-bootstrap lower bound (10,000 resamples, seed 42).
No neural model is trained and no GPU is needed.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import pandas as pd

from offenseval_tr import baselines, data, metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLMS = [("Qwen3-8B (pre-specified)", "qwen3-8b"),
        ("Gemma-2-9B (pre-specified)", "gemma-2-9b"),
        ("Qwen3-14B", "qwen3-14b"),
        ("Gemma-4-12B", "gemma-4-12b"),
        ("Gemma-4-26B-A4B (exploratory)", "gemma-4-26b-a4b")]


def mean_sd(values):
    m = sum(values) / len(values)
    sd = (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
    return m, sd


def matches(a, b, tol=1e-9):
    """Compare JSON values, allowing float noise within tol."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(matches(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    return a == b


def tfidf_runs(test, train):
    """Refit TF-IDF on subsets 1..10 (750 labels) and predict the test tweets."""
    runs = []
    for k in range(1, 11):
        sample = data.subset(train, 750, k)
        predict = baselines.tfidf_lr(sample.text, sample.label)
        runs.append(predict(test.text))
    return runs


def berturk_runs(test):
    """Load the saved BERTurk-750 test predictions with their CV thresholds."""
    runs = []
    for k in range(1, 11):
        stem = os.path.join(ROOT, "results", "finetune", "berturk", f"n750_run{k}")
        with open(stem + ".json") as f:
            threshold = float(json.load(f)["threshold"])
        scores = pd.read_csv(stem + "_test_scores.csv", dtype={"id": str}).set_index("id")
        assert scores.index.is_unique and set(scores.index) == set(test.id), stem
        runs.append((scores.loc[test.id, "score"] > threshold).to_numpy())
    return runs


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "test_summary.json")
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate_test.py"),
                        "--scoring", "v2", "--out", out], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        with open(out) as f:
            summary = json.load(f)
    with open(os.path.join(ROOT, "results", "test_summary.json")) as f:
        archived = json.load(f)
    same = matches(summary, archived)
    with open(os.path.join(ROOT, "results", "baseline", "test_curve.json")) as f:
        curve = json.load(f)

    corpus = data.load(os.path.join(ROOT, "offenseval2020-turkish.zip"))
    test = corpus["test"].reset_index(drop=True)
    train = data.make_splits(corpus["train"])[0]
    tf_runs = tfidf_runs(test, train)
    tf_f1 = [metrics.macro_f1(test.label, p) for p in tf_runs]
    tfidf_750 = curve["curve"]["750"]
    if len(tf_f1) != len(tfidf_750) or any(abs(a - b) > 1e-7 for a, b in zip(tf_f1, tfidf_750)):
        same = False
    gap_tf, lower_tf, _, _ = metrics.paired_bootstrap_runs(test.label, berturk_runs(test), tf_runs)

    groups, comps = summary["groups"], summary["comparisons"]
    bert = groups["berturk_750"]
    n, off = summary["n_test"], summary["test_off"]
    always_not = 0.5 * (2 * (n - off) / (2 * (n - off) + off))  # F1(NOT)/2; F1(OFF) = 0

    rows = [("Always NOT", "—", "1", f"{always_not:.3f}", "—", "—")]
    m, sd = mean_sd(tfidf_750)
    rows.append(("TF-IDF + LR", "750", str(len(tfidf_750)), f"{m:.3f} ± {sd:.3f}",
                 f"{gap_tf:+.3f}", f"{lower_tf:+.3f} (post hoc)"))
    full = curve["curve"]["30000"]
    full = full[0] if isinstance(full, list) else full
    rows.append(("TF-IDF + LR", "30,000", "1", f"{full:.3f}", "—", "—"))
    rows.append(("BERTurk (CV threshold)", "750", str(bert["n_runs"]),
                 f"{bert['mean']:.3f} ± {bert['sd']:.3f}", "reference", "—"))
    for label, key in LLMS:
        g = groups[f"{key}_fewshot_v2"]
        c = comps[f"berturk_750_vs_{key}_fewshot_v2"]
        rows.append((label, "750", str(g["n_runs"]), f"{g['mean']:.3f} ± {g['sd']:.3f}",
                     f"{c['gap']:+.3f}", f"{c['one_sided_lower_95']:+.3f}"))

    print("| System | Labels | Runs | Test macro-F1 (mean ± SD) | BERTurk − system | One-sided 95% LB |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()
    print("Recomputed summary matches results/test_summary.json:", same)
    if not same:
        sys.exit(1)


if __name__ == "__main__":
    main()
