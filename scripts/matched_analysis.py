"""Compare Gemma-2 instruction languages and scoring positions on the same GPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from offenseval_tr import data, llm, metrics
from paper_analysis import read


def analyze(folder):
    train, dev = data.make_splits(data.load()["train"])
    model = "gemma-2-9b"
    settings, groups = set(), {}
    report = {"model": model, "split": "dev", "runs": [], "groups": {}, "comparisons": {}}
    for k in range(1, 4):
        sample = data.subset(train, 750, k)
        _, example_ids = llm.select_examples(sample, k)
        calibration = sample[~sample.id.isin(example_ids)]
        for lang, tag in (("tr", ""), ("en", "_en")):
            stem = folder / model / f"fewshot_v3{tag}_run{k}"
            rec = json.loads(stem.with_suffix(".json").read_text())
            if (rec["run"] != k or rec["model"] != model or rec["instruction_language"] != lang
                    or rec["scoring"] != "v3" or rec["mode"] != "fewshot" or rec["use_system"]
                    or rec["shuffled_examples"] or rec["example_order_seed"] is not None
                    or rec["answer_prefix"] != "Cevap:"):
                raise ValueError(f"{stem}: unexpected prompt configuration")
            timing = rec["timing"]
            if any(timing.get(f"{s}_fp32_fallback") for s in ("cal", "dev")):
                raise ValueError(f"{stem}: reduced-precision fallback")
            settings.add((timing["gpu"], timing["batch"], rec["max_answer_tokens"],
                          rec["answer_mass_threshold"], json.dumps(rec["option_ids"], sort_keys=True)))
            cal, evaluation = read(stem, "cal", calibration), read(stem, "dev", dev)
            for frame in (cal, evaluation):
                initial = frame.answer_position == 0
                if (not np.isfinite(frame.initial_score).all() or
                        not np.array_equal(frame.initial_score[initial], frame.score[initial])):
                    raise ValueError(f"{stem}: inconsistent position-zero scores")
            for name, column in (("first", "initial_score"), ("search", "score")):
                t, _ = metrics.best_threshold(cal.label, cal[column])
                pred = evaluation[column].to_numpy() > t
                if name == "search" and (not np.isclose(rec["threshold"], t) or
                                         not np.array_equal(pred, evaluation.pred == "OFF")):
                    raise ValueError(f"{stem}: could not reproduce search predictions")
                groups.setdefault(f"{lang}_{name}", []).append(pred)
                report["runs"].append(dict(language=lang, run=k, scoring=name, threshold=t,
                                            dev_macro_f1=metrics.macro_f1(dev.label, pred),
                                            later_cal=int((cal.answer_position > 0).sum()),
                                            later_dev=int((evaluation.answer_position > 0).sum())))
    if len(settings) != 1:
        raise ValueError("Execution or scoring configuration varied")
    gpu, batch, limit, mass, _ = settings.pop()
    report.update(gpu=gpu, batch=batch, max_answer_tokens=limit, answer_mass_threshold=mass)
    for name, runs in groups.items():
        values = [metrics.macro_f1(dev.label, p) for p in runs]
        report["groups"][name] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
    for a, b in [("en_first", "tr_first"), ("tr_search", "tr_first"), ("en_search", "en_first")]:
        gap, _, _, ci = metrics.paired_bootstrap_runs(dev.label, groups[a], groups[b])
        report["comparisons"][f"{a}_minus_{b}"] = dict(
            gap=gap, tweet_ci95=ci, changed=int(np.count_nonzero(np.stack(groups[a]) != np.stack(groups[b]))))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("results/matched"))
    folder = parser.parse_args().folder
    summary = analyze(folder)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["groups"], summary["comparisons"])
