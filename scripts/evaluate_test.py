#!/usr/bin/env python
"""Evaluate saved test predictions after the method freeze.

Run only after every method has been frozen and its test scores have been written.
The script reads test labels, but never feeds them back into a prompt, threshold
or model-selection decision.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from offenseval_tr import data
from offenseval_tr.metrics import macro_f1, macro_f1_rows, paired_bootstrap_runs

ROOT = "results"
SEED = 42
N_BOOT = 10_000


def _aligned_test():
    test = data.load()["test"].reset_index(drop=True)
    return test, test.id.astype(str).tolist()


def _read_scores(path, ids):
    d = pd.read_csv(path)
    d["id"] = d.id.astype(str)
    if d.id.tolist() != ids:
        d = d.set_index("id").loc[ids].reset_index()
    return d


def _runs_ci(y, runs, n=N_BOOT, seed=SEED, chunk=500):
    """95% percentile interval for the mean macro-F1 over runs."""
    preds = np.stack([np.asarray(p, dtype=bool) for p in runs])
    rng = np.random.default_rng(seed)
    scores = []
    for start in range(0, n, chunk):
        idx = rng.integers(0, len(y), (min(chunk, n - start), len(y)))
        yy = y[idx][:, None, :]
        scores.append(macro_f1_rows(yy, preds[:, idx].transpose(1, 0, 2)).mean(1))
    return [float(v) for v in np.percentile(np.concatenate(scores), [2.5, 97.5])]


def _off_rates(y, pred):
    tp = int((y & pred).sum())
    return tp / max(int(pred.sum()), 1), tp / max(int(y.sum()), 1)


def _summarize(name, y, runs):
    f1 = [macro_f1(y, p) for p in runs]
    prec_rec = [_off_rates(y, p) for p in runs]
    return {
        "name": name,
        "n_runs": len(runs),
        "f1_per_run": f1,
        "mean": float(np.mean(f1)),
        "sd": float(np.std(f1, ddof=1)) if len(f1) > 1 else 0.0,
        "ci95": _runs_ci(y, runs),
        "off_precision": float(np.mean([x[0] for x in prec_rec])),
        "off_recall": float(np.mean([x[1] for x in prec_rec])),
    }


def _load_berturk(ids, size=750):
    runs = []
    for path in sorted(glob.glob(f"{ROOT}/finetune/berturk/n{size}_run*.json")):
        rec = json.load(open(path))
        k = rec["run"]
        csv = f"{ROOT}/finetune/berturk/n{size}_run{k}_test_scores.csv"
        if not os.path.exists(csv):
            continue
        d = _read_scores(csv, ids)
        runs.append((d.score.to_numpy() >= float(rec.get("threshold", 0.5)), rec))
    return runs


def _load_xlmr(ids, size=750):
    runs = []
    for path in sorted(glob.glob(f"{ROOT}/finetune/xlmr-base/n{size}_run*.json")):
        rec = json.load(open(path))
        k = rec["run"]
        csv = f"{ROOT}/finetune/xlmr-base/n{size}_run{k}_test_scores.csv"
        if not os.path.exists(csv):
            continue
        d = _read_scores(csv, ids)
        runs.append((d.score.to_numpy() >= float(rec.get("threshold", 0.5)), rec))
    return runs


def _load_llm(model, prefix, ids):
    directory = f"{ROOT}/llm/{model}"
    runs = []
    for path in sorted(glob.glob(f"{directory}/{prefix}_run*.json")):
        if "_test_scores" in path:
            continue
        rec = json.load(open(path))
        stem = os.path.basename(path)[:-5]
        csv = f"{directory}/{stem}_test_scores.csv"
        if not os.path.exists(csv):
            continue
        d = _read_scores(csv, ids)
        runs.append((d.score.to_numpy() > float(rec["threshold"]), rec))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scoring", choices=("v2", "v3"), default="v2",
                    help="scoring version to evaluate; v3 writes test_summary_v3.json by default")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    test, ids = _aligned_test()
    y = (test.label == "OFF").to_numpy()
    groups = {}
    group_runs = {}

    berturk = _load_berturk(ids, 750)
    if berturk:
        group_runs["berturk_750"] = [p for p, _ in berturk]
        groups["berturk_750"] = _summarize("berturk_750", y, group_runs["berturk_750"])

    xlmr = _load_xlmr(ids, 750)
    if xlmr:
        group_runs["xlmr-base_750"] = [p for p, _ in xlmr]
        groups["xlmr-base_750"] = _summarize("xlmr-base_750", y, group_runs["xlmr-base_750"])

    if args.scoring == "v2":
        llm_specs = [
            ("gemma-2-9b", "fewshot_v2", "gemma-2-9b_fewshot_v2"),
            ("gemma-2-9b", "fewshot_v2_shuf", "gemma-2-9b_fewshot_v2_shuf"),
            ("gemma-2-9b", "zeroshot_v2", "gemma-2-9b_zeroshot_v2"),
            ("qwen3-8b", "fewshot_v2", "qwen3-8b_fewshot_v2"),
            ("qwen3-8b", "zeroshot_v2", "qwen3-8b_zeroshot_v2"),
            ("qwen3-14b", "fewshot_v2", "qwen3-14b_fewshot_v2"),
            ("qwen3-14b", "zeroshot_v2", "qwen3-14b_zeroshot_v2"),
            ("gemma-4-12b", "fewshot_v2", "gemma-4-12b_fewshot_v2"),
            ("gemma-4-12b", "zeroshot_v2", "gemma-4-12b_zeroshot_v2"),
            ("gemma-4-26b-a4b", "fewshot_v2", "gemma-4-26b-a4b_fewshot_v2"),
            ("gemma-4-26b-a4b", "zeroshot_v2", "gemma-4-26b-a4b_zeroshot_v2"),
        ]
    else:
        llm_specs = [
            (model, "fewshot_v3", f"{model}_fewshot_v3")
            for model in ("gemma-2-9b", "qwen3-8b", "qwen3-14b", "gemma-4-12b", "gemma-4-26b-a4b")
        ]
    for model, prefix, name in llm_specs:
        runs = _load_llm(model, prefix, ids)
        if runs:
            group_runs[name] = [p for p, _ in runs]
            groups[name] = _summarize(name, y, group_runs[name])

    comparisons = {}
    if "berturk_750" in group_runs:
        base = group_runs["berturk_750"]
        for name, runs in group_runs.items():
            if name == "berturk_750" or not name.startswith(("gemma-", "qwen")):
                continue
            gap, lower, wins, ci = paired_bootstrap_runs(y, base, runs, n=N_BOOT)
            comparisons[f"berturk_750_vs_{name}"] = {
                "gap": gap, "one_sided_lower_95": lower, "win_rate": wins,
                "ci95": ci, "passes_rule": bool(gap >= 0.02 and lower > 0),
            }

    out = {"n_test": len(test), "test_off": int(y.sum()), "groups": groups,
           "comparisons": comparisons, "scoring": args.scoring}
    out_path = args.out or (
        f"{ROOT}/test_summary.json" if args.scoring == "v2"
        else f"{ROOT}/test_summary_v3.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    for name, g in groups.items():
        print(f"{name:32s} {g['mean']:.4f} ± {g['sd']:.4f} "
              f"CI [{g['ci95'][0]:.4f}, {g['ci95'][1]:.4f}]")
    for name, c in comparisons.items():
        print(f"{name}: gap={c['gap']:+.4f} lower={c['one_sided_lower_95']:+.4f} "
              f"wins={c['win_rate']:.3f} rule={c['passes_rule']}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
