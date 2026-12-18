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
    d = pd.read_csv(path, dtype={"id": str})
    if not d.id.is_unique or set(d.id) != set(ids) or len(d) != len(ids):
        raise ValueError(f"{path}: duplicate, missing or unexpected test IDs")
    if not np.isfinite(d.score).all():
        raise ValueError(f"{path}: non-finite scores")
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


def _load_runs(model, ids, scoring=None):
    encoder = scoring is None
    directory = f"{ROOT}/{'finetune' if encoder else 'llm'}/{model}"
    prefix = "n750" if encoder else f"fewshot_{scoring}"
    expected = range(1, 11 if encoder else 4)
    stems = {f"{directory}/{prefix}_run{k}" for k in expected}
    for suffix in (".json", "_test_scores.csv"):
        found = {p.removesuffix(suffix) for p in glob.glob(f"{directory}/{prefix}_run*{suffix}")
                 if not p.endswith("_test_scores.json")}
        if found != stems:
            raise ValueError(f"{model}: incomplete or unexpected runs {sorted(found ^ stems)}")
    runs = []
    for stem in sorted(stems):
        with open(stem + ".json") as f:
            rec = json.load(f)
        if rec["model"] != model or stem != f"{directory}/{prefix}_run{rec['run']}":
            raise ValueError(f"{stem}: inconsistent run identity")
        threshold = float(rec.get("threshold", 0.5) if model == "xlmr-base" else rec["threshold"])
        if not np.isfinite(threshold):
            raise ValueError(f"{stem}: invalid threshold")
        if encoder:
            method = "cv" if model == "berturk" else "fixed"
            if rec["size"] != 750 or rec.get("threshold_method", "fixed") != method:
                raise ValueError(f"{stem}: wrong training configuration")
        else:
            with open(stem + "_test_scores.json") as f:
                meta = json.load(f)
            for item in (rec, meta):
                if (item["scoring"] != scoring or item["threshold"] != threshold
                        or item["run"] != rec["run"] or item["model"] != model
                        or item["mode"] != "fewshot" or item.get("shuffled_examples")):
                    raise ValueError(f"{stem}: mismatched scoring metadata")
            for key in ("answer_mass_threshold", "max_answer_tokens", "use_system",
                        "instruction_language", "example_order_seed"):
                if key in meta and meta[key] != rec.get(key, {"use_system": False, "instruction_language": "tr"}.get(key)):
                    raise ValueError(f"{stem}: mismatched {key}")
            if meta["n_test"] != len(ids) or rec.get("instruction_language", "tr") != "tr":
                raise ValueError(f"{stem}: wrong data or prompt")
        scores = _read_scores(stem + "_test_scores.csv", ids)
        pred = scores.score >= threshold if encoder else scores.score > threshold
        if not np.array_equal(scores.pred, np.where(pred, "OFF", "NOT")):
            raise ValueError(f"{stem}: inconsistent predictions")
        runs.append(pred.to_numpy())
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

    for model in ("berturk", "xlmr-base"):
        group_runs[f"{model}_750"] = _load_runs(model, ids)
    for model in ("gemma-2-9b", "qwen3-8b", "qwen3-14b", "gemma-4-12b", "gemma-4-26b-a4b"):
        group_runs[f"{model}_fewshot_{args.scoring}"] = _load_runs(model, ids, args.scoring)
    for name, runs in group_runs.items():
        groups[name] = _summarize(name, y, runs)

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
