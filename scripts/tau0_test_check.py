#!/usr/bin/env python
"""Post-hoc check: v2 LLM test macro-F1 with the default threshold (tau = 0).

Reads the saved v2 test score files and the fixed test labels in
results/baseline/test_ids.csv. Nothing here feeds back into a method choice;
the result is reported as a post-hoc analysis (Discussion, Section VIII-A).
"""
import glob
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

MODELS = ["gemma-2-9b", "qwen3-8b", "qwen3-14b", "gemma-4-12b", "gemma-4-26b-a4b"]
OUT = "results/tau0_test_check.json"


def main():
    labels = pd.read_csv("results/baseline/test_ids.csv").set_index("id")["label"]
    out = {}
    for model in MODELS:
        rows = []
        for path in sorted(glob.glob(f"results/llm/{model}/fewshot_v2_run?_test_scores.csv")):
            d = pd.read_csv(path).set_index("id")
            y = labels.loc[d.index]
            default = np.where(d["score"] > 0, "OFF", "NOT")
            rows.append({
                "file": path,
                "macro_f1_tau0": f1_score(y, default, average="macro"),
                "macro_f1_calibrated": f1_score(y, d["pred"], average="macro"),
                "share_off_tau0": float((default == "OFF").mean()),
            })
        out[model] = {
            "runs": rows,
            "mean_tau0": float(np.mean([r["macro_f1_tau0"] for r in rows])),
            "mean_calibrated": float(np.mean([r["macro_f1_calibrated"] for r in rows])),
        }
        print(f"{model:12s} tau0 {out[model]['mean_tau0']:.3f}  calibrated {out[model]['mean_calibrated']:.3f}")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
