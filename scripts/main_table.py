#!/usr/bin/env python
"""Reproduce the paper's main results table (frozen test set) in one command.

    uv run python scripts/main_table.py

The script re-runs scripts/evaluate_test.py on the archived test predictions
(it downloads the official OffensEval-TR zip if needed and checks its hash),
writes the summary to a temporary file, checks it against
results/test_summary.json, and prints one Markdown row per system:
mean ± SD over runs, the gap to BERTurk-750 (BERTurk minus system) and the
one-sided 95% paired-bootstrap lower bound (10,000 resamples, seed 42).
No model is trained and no GPU is needed.
"""
import json
import os
import subprocess
import sys
import tempfile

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


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "test_summary.json")
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate_test.py"),
                        "--scoring", "v2", "--out", out], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        summary = json.load(open(out))
    archived = json.load(open(os.path.join(ROOT, "results", "test_summary.json")))
    same = summary == archived
    curve = json.load(open(os.path.join(ROOT, "results", "baseline", "test_curve.json")))

    groups, comps = summary["groups"], summary["comparisons"]
    bert = groups["berturk_750"]
    n, off = summary["n_test"], summary["test_off"]
    always_not = 0.5 * (2 * (n - off) / (2 * (n - off) + off))  # F1(NOT)/2; F1(OFF) = 0

    rows = [("Always NOT", "—", "1", f"{always_not:.3f}", "—", "—")]
    tfidf_750 = curve["curve"]["750"]
    m, sd = mean_sd(tfidf_750)
    rows.append(("TF-IDF + LR", "750", str(len(tfidf_750)), f"{m:.3f} ± {sd:.3f}",
                 f"{bert['mean'] - m:+.3f}", "see presentation/check_results.py"))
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
    print("Recomputed summary identical to results/test_summary.json:", same)
    if not same:
        sys.exit(1)


if __name__ == "__main__":
    main()
