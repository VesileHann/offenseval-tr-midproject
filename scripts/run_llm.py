#!/usr/bin/env python
"""Run zero-shot or 8-example + 742-label threshold calibration."""
import argparse
import os

from offenseval_tr import data, llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(llm.MODEL_IDS))
    ap.add_argument("--mode", default="fewshot", choices=("fewshot", "zeroshot"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--start-run", type=int, default=1)
    ap.add_argument("--scoring", choices=["v1", "v2", "v3"], default="v2",
                    help="v1 = archived first-user-turn scoring; v2 = assistant-turn prefix, "
                         "A/' A' variants, fp32 option logits (default); v3 = v2 plus "
                         "multi-token answer search")
    ap.add_argument("--max-answer-tokens", type=int, default=8,
                    help="v3: maximum prefix tokens before the A/B answer")
    ap.add_argument("--answer-mass-threshold", type=float, default=0.5,
                    help="v3: minimum A+B probability required to accept a token position")
    ap.add_argument("--shuffle", action="store_true", help="shuffle the order of the 8 examples")
    ap.add_argument("--instruction-language", choices=["tr", "en"], default="tr",
                    help="task-instruction language; en is Ablation B")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="results/llm")
    ap.add_argument("--zip", default="offenseval2020-turkish.zip")
    args = ap.parse_args()
    loaded = data.load(args.zip)
    train, dev = data.make_splits(loaded["train"])
    llm.run(args.model, train, dev, os.path.join(args.out, args.model), args.mode,
            args.runs, args.batch, token=os.environ.get("HF_TOKEN"),
            start_run=args.start_run, scoring=args.scoring, shuffle=args.shuffle,
            instruction_language=args.instruction_language,
            max_answer_tokens=args.max_answer_tokens,
            answer_mass_threshold=args.answer_mass_threshold)


if __name__ == "__main__":
    main()
