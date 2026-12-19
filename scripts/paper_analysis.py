"""Regenerate secondary analyses from archived scores, without GPU inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from offenseval_tr import data, metrics

MODELS = ("gemma-2-9b", "qwen3-8b", "qwen3-14b", "gemma-4-12b", "gemma-4-26b-a4b")
SIZES = (10, 25, 50, 100, 250, 742)


def read(stem, split, frame):
    path = f"{stem}_{split}_scores.csv"
    df = pd.read_csv(path, dtype={"id": str}).set_index("id")
    if not df.index.is_unique or set(df.index) != set(frame.id) or not np.isfinite(df.score).all():
        raise ValueError(path)
    df = df.loc[frame.id]
    if split != "test" and not np.array_equal(df.label, frame.label):
        raise ValueError(f"label mismatch in {path}")
    return df


def calibration(cal, dev, seed):
    y = (cal.label == "OFF").to_numpy()
    rng = np.random.default_rng(seed)
    results = []
    for size in SIZES:
        n = round(size * y.mean())
        rows = []
        for label, count in ((True, n), (False, size - n)):
            pool = np.flatnonzero(y == label)
            rows.append(rng.permuted(np.tile(pool, (500 if size < len(y) else 1, 1)), axis=1)[:, :count])
        idx = np.column_stack(rows)
        t = metrics.batch_thresholds(y[idx], cal.score.to_numpy()[idx])
        f = metrics.macro_f1_rows((dev.label == "OFF").to_numpy(), dev.score.to_numpy() > t[:, None])
        results.append([float(f.mean()), float(f.std(ddof=1)) if len(f) > 1 else 0.0])
    return results


def describe(labels, preds):
    y = (labels == "OFF").to_numpy()
    f = [metrics.macro_f1(y, p) for p in preds]
    off = [2 * (y & p).sum() / (y.sum() + p.sum()) for p in preds]
    return dict(mean=float(np.mean(f)), sd=float(np.std(f, ddof=1)), off=float(np.mean(off)),
                not_f1=float(2*np.mean(f) - np.mean(off)),
                errors=float(np.mean([np.count_nonzero(p != y) for p in preds])))


def main():
    release = data.load()
    train, dev = data.make_splits(release["train"])
    frames = {"dev": dev, "test": release["test"]}
    base = {key: [] for key in frames}
    for k in range(1, 11):
        stem = f"results/finetune/berturk/n750_run{k}"
        t = json.loads(Path(stem + ".json").read_text())["threshold"]
        oof = pd.read_csv(stem + "_cv_oof.csv", dtype={"id": str})
        subset = data.subset(train, 750, k)
        if (len(oof) != 750 or set(oof.id) != set(subset.id)
                or not np.array_equal(oof.label, subset.set_index("id").loc[oof.id].label)
                or not np.isclose(metrics.best_threshold(oof.label, oof.score)[0], t)):
            raise ValueError(stem)
        for key, frame in frames.items():
            base[key].append(read(stem, key, frame).score.to_numpy() >= t)
    curve = {}
    for size, count in ((250, 10), (750, 10), (2000, 10), (6000, 3), (30000, 3)):
        if size == 750:
            curve[size] = base["dev"]
        else:
            curve[size] = [read(f"results/finetune/berturk/n{size}_run{k}", "dev", dev).score.to_numpy() >= 0.5
                           for k in range(1, count + 1)]
    result = {"sizes": SIZES, "draws": 500, "bootstrap": 10000, "seed": 42, "models": {}}
    result["berturk_dev"] = {size: describe(dev.label, preds) for size, preds in curve.items()}
    for model in MODELS:
        curves, times = [], []
        runs = {key: [] for key in frames}
        changes = dict.fromkeys(frames, 0)
        later = dict.fromkeys(["cal", *frames], 0)
        for k in range(1, 4):
            stem = f"results/llm/{model}/fewshot_v2_run{k}"
            rec = json.loads(Path(stem + ".json").read_text())
            times.append(rec["timing"])
            sample = data.subset(train, 750, k)
            examples = [i for j, label in enumerate(("OFF", "NOT"))
                        for i in sample[sample.label == label].sample(4, random_state=42+100*k+j).id]
            cal = sample[~sample.id.isin(examples)]
            for key, frame in {"cal": cal, **frames}.items():
                a = read(stem, key, frame)
                b = read(stem.replace("_v2_", "_v3_"), key, frame)
                later[key] += int((b.answer_position != 0).sum())
                if key == "cal":
                    if not np.allclose(metrics.best_threshold(a.label, a.score),
                                       [rec["threshold"], rec["cal_macro_f1"]]):
                        raise ValueError(stem)
                    scores = a
                else:
                    changes[key] += int((a.pred != b.pred).sum())
                    runs[key].append(a.score.to_numpy() > rec["threshold"])
                    if key == "dev":
                        curves.append(calibration(scores, a, 42+k))
        stats = result["models"][model] = {
            "calibration": np.mean(curves, axis=0).tolist(), "changed": changes, "later": later,
            "gpu": sorted({t["gpu"] for t in times}), "batch": sorted({t["batch"] for t in times}),
            "seconds": sum(t["dev_s"] + t["cal_s"] for t in times),
            "throughput": [t["dev_tweets_per_s"] for t in times]}
        for key, frame in frames.items():
            y = (frame.label == "OFF").to_numpy()
            matched = np.mean([metrics.macro_f1(y, p) for p in base[key][:3]])
            stats[key] = {"matched_bert": float(matched),
                          "matched_gap": float(matched - np.mean([metrics.macro_f1(y, p) for p in runs[key]])),
                          "two_level_ci": metrics.two_level_ci(y, base[key], runs[key]),
                          "mean_common_errors": float(np.mean([((a != y) & (b != y)).sum()
                                                               for a in base[key] for b in runs[key]]))}
        stats["dev"].update(describe(dev.label, runs["dev"]))
        stats["budget_comparisons"] = {}
        budgets = [750, 2000, 6000, 30000] if model in ("qwen3-14b", "gemma-4-12b", "gemma-4-26b-a4b") else [750]
        for size in budgets:
            gap, lower, wins, ci = metrics.paired_bootstrap_runs(dev.label, curve[size], runs["dev"])
            stats["budget_comparisons"][size] = dict(gap=gap, lower=lower, wins=wins, ci=ci,
                                                       passes=gap >= 0.02 and lower > 0)
        print(model, stats["budget_comparisons"], flush=True)
    Path("results/paper_analysis.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
