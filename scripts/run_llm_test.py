#!/usr/bin/env python
"""Score the frozen test set with the prompts and threshold of saved dev runs.

The dev JSON must exist first: it supplies the run's threshold, scoring version,
example-order seed and (for few-shot) the same 8 examples. The shared loader joins test labels, but scoring uses only IDs and texts.
Use scripts/evaluate_test.py after the predictions are saved.
"""
import argparse
import json
import os

import pandas as pd

from offenseval_tr import data, llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(llm.MODEL_IDS))
    ap.add_argument("--mode", default="fewshot", choices=("fewshot", "zeroshot"))
    ap.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--scoring", default="v2", choices=("v1", "v2", "v3"))
    ap.add_argument("--max-answer-tokens", type=int, default=8)
    ap.add_argument("--answer-mass-threshold", type=float, default=0.5)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--instruction-language", choices=["tr", "en"], default="tr",
                    help="score the runs written by run_llm.py with the same option (en adds the _en tag)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default="results/llm")
    ap.add_argument("--zip", default="offenseval2020-turkish.zip")
    args = ap.parse_args()
    import torch

    loaded = data.load(args.zip)
    train, _dev = data.make_splits(loaded["train"])
    test = loaded["test"]
    out_dir = os.path.join(args.out, args.model)
    # Same file naming as llm.run(): scoring version (v2/v3), then shuf, then a non-Turkish language.
    parts = [] if args.scoring == "v1" else [args.scoring]
    if args.shuffle:
        parts.append("shuf")
    if args.instruction_language != "tr":
        parts.append(args.instruction_language)
    tag = "_" + "_".join(parts) if parts else ""
    stems = [f"{args.mode}{tag}_run{k}" for k in args.runs]
    records = {}
    for run_id, stem in zip(args.runs, stems):
        path = os.path.join(out_dir, stem + ".json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"dev run not found: {path}")
        rec = json.load(open(path))
        if rec.get("scoring", "v1") != args.scoring:
            raise ValueError(f"{path} is {rec.get('scoring', 'v1')}, not {args.scoring}")
        if rec.get("instruction_language", "tr") != args.instruction_language:
            raise ValueError(f"{path} uses instruction_language={rec.get('instruction_language', 'tr')}")
        if bool(rec.get("shuffled_examples", False)) != args.shuffle:
            raise ValueError(f"{path} has shuffled_examples={rec.get('shuffled_examples')}")
        if rec["model"] != args.model or rec["run"] != run_id:
            raise ValueError(f"{path}: model or run mismatch")
        if args.scoring == "v3" and (args.max_answer_tokens != rec["max_answer_tokens"]
                                     or args.answer_mass_threshold != rec["answer_mass_threshold"]):
            raise ValueError(f"{path}: use the same search settings as calibration")
        records[stem] = rec

    model, tok, load_s = llm.load_model(args.model, os.environ.get("HF_TOKEN"))
    v3 = args.scoring == "v3"
    v2 = args.scoring in ("v2", "v3")
    ids = llm.option_ids(tok, variants=v2)
    os.makedirs(out_dir, exist_ok=True)
    for k, stem in zip(args.runs, stems):
        rec = records[stem]
        if args.mode == "fewshot":
            tr = data.subset(train, 750, k).reset_index(drop=True)
            examples, _ex_ids = llm.select_examples(tr, k)
            order_seed = rec.get("example_order_seed")
        else:
            examples, order_seed = [], None
        prefix = rec.get("answer_prefix", "Cevap:")
        use_system = bool(rec.get("use_system", False))
        instruction_language = rec.get("instruction_language", "tr")
        prompts = [llm.make_prompt(tok, t, examples, v2, order_seed, prefix, use_system,
                                  instruction_language)
                   for t in test.text]
        if v3:
            scores, timing = llm.score_texts_multi(
                model, tok, prompts, ids, args.batch,
                max_answer_tokens=args.max_answer_tokens,
                answer_mass_threshold=args.answer_mass_threshold, fp32=True)
        else:
            scores, timing = llm.score_texts(model, tok, prompts, ids, args.batch, v2)
        threshold = float(rec["threshold"])
        pred = ["OFF" if s > threshold else "NOT" for s in scores]
        out = {
            "model": args.model, "mode": args.mode, "run": k,
            "scoring": args.scoring, "shuffled_examples": args.shuffle,
            "threshold": threshold, "n_test": len(test),
            "load_s": load_s, "test_s": timing["seconds"], "test_tokens": timing["tokens"],
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "batch": args.batch, "instruction_language": instruction_language,
            "use_system": use_system, "example_order_seed": order_seed,
            "torch": torch.__version__,
        }
        if v2:
            out["test_option_mass"] = llm._mass_summary(timing["log_mass"])
        if v3:
            out["answer_mass_threshold"] = args.answer_mass_threshold
            out["max_answer_tokens"] = args.max_answer_tokens
            out["answer_positions"] = llm._position_summary(timing["answer_positions"])
        with open(os.path.join(out_dir, stem + "_test_scores.json"), "w") as f:
            json.dump(out, f, indent=2)
        df = pd.DataFrame({"id": test.id, "score": scores, "pred": pred})
        if v2:
            df["log_option_mass"] = timing["log_mass"]
        if v3:
            df["answer_position"] = timing["answer_positions"]
            df["initial_score"] = timing["initial_scores"]
            df["answer_prefix"] = timing["answer_prefixes"]
        df.to_csv(os.path.join(out_dir, stem + "_test_scores.csv"), index=False)
        print(f"{args.model} {stem}: test pass {timing['seconds']:.0f}s "
              f"threshold={threshold:.4f}", flush=True)


if __name__ == "__main__":
    main()
