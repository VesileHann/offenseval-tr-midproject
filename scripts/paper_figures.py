"""Rebuild the article figures. Run with uv run --with matplotlib scripts/paper_figures.py."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False, "axes.axisbelow": True,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
                     "font.family": "DejaVu Sans", "svg.hashsalt": "offenseval"})
BLUE, RED, GRAY = "#20558c", "#ae3828", "#455365"


def save(fig, name):
    fig.savefig(f"paper/{name}.svg", bbox_inches="tight", pad_inches=0.04, metadata={"Date": None})
    plt.close(fig)


def curves():
    summary = json.loads(Path("results/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    sizes = [250, 750, 2000, 6000, 30000]
    for name, color, marker in [("BERTurk", BLUE, "o"), ("TF-IDF", RED, "s")]:
        values = [summary["finetune"][f"berturk_{n}"]["dev_macro_f1"] if name == "BERTurk"
                  else summary["dev_curve"][str(n)] for n in sizes]
        ax.errorbar(sizes, [np.mean(x) for x in values],
                    yerr=[np.std(x, ddof=1) if len(x) > 1 else 0 for x in values], marker=marker,
                    capsize=3, color=color, label=name, lw=1.6, markersize=4)
    def mean(model):
        return summary["llm"][model + "_fewshot_v2"]["mean"]
    trio = np.mean([mean(m) for m in ("gemma-2-9b", "gemma-4-12b", "qwen3-14b")])
    for value, name, style in [(mean("gemma-4-26b-a4b"), "Gemma-4-26B-A4B", "-"),
                               (trio, "Three LLMs", "--"), (mean("qwen3-8b"), "Qwen3-8B", ":"),
                               (summary["majority_dev"], "Always NOT", "-.")]:
        ax.axhline(value, color=GRAY, linestyle=style, label=name, lw=1.25)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{v:,}" for v in sizes])
    ax.minorticks_off()
    ax.set(xlabel="Training labels", ylabel="Development macro-F1", ylim=(0.42, 0.86))
    ax.grid(axis="y", color="#e3e7eb")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), columnspacing=1)
    save(fig, "fig1")


def distributions():
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.35), sharey=True)
    for ax, name in zip(axes, ["Gemma-2-9B", "Qwen3-14B", "Gemma-4-12B"]):
        stem = f"results/llm/{name.lower()}/fewshot_v2_run1"
        data = pd.read_csv(stem + "_cal_scores.csv")
        t = json.loads(Path(stem + ".json").read_text())["threshold"]
        bins = np.histogram_bin_edges(data.score, bins=28)
        for label, color in (("NOT", BLUE), ("OFF", RED)):
            ax.hist(data.score[data.label == label], bins=bins, color=color, alpha=0.75,
                    label=label, histtype="stepfilled" if label == "NOT" else "step", linewidth=1.4)
        ax.axvline(0, color="black", linestyle=":", lw=1.2, label="Default")
        ax.axvline(t, color="black", linestyle="--", lw=1.1, label="Calibrated")
        ax.grid(axis="y", color="#e3e7eb")
        ax.set(title=name, xlabel="Score")
    axes[0].set_ylabel("Tweets")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.03))
    save(fig, "fig2")


if __name__ == "__main__":
    curves()
    distributions()
