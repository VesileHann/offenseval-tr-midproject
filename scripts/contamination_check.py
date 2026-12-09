#!/usr/bin/env python
"""Post-hoc contamination check: generate exact completions for test tweets.

The model is shown the first N test tweets in a zero-shot v2 prompt. Labels are
never included in the prompt. We record the exact generated completion and
report how many are exactly A/B and how often they agree with the gold label.
This is a qualitative check, not proof of contamination.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import torch

from offenseval_tr import data, llm


LABEL = re.compile(r"^\s*([AB])\b")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=sorted(llm.MODEL_IDS))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--out", default="results/contamination")
    ap.add_argument("--zip", default="offenseval2020-turkish.zip")
    args = ap.parse_args()

    loaded = data.load(args.zip)
    test = loaded["test"].head(args.limit).reset_index(drop=True)
    os.makedirs(args.out, exist_ok=True)

    for model_key in args.models:
        model, tok, load_s = llm.load_model(model_key, os.environ.get("HF_TOKEN"))
        use_system = model_key.startswith("qwen3")
        prompts = [
            llm.make_prompt(tok, text, [], prefill=True, use_system=use_system)
            for text in test.text
        ]
        rows = []
        for start in range(0, len(prompts), args.batch):
            batch = prompts[start:start + args.batch]
            enc = tok(batch, padding=True, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            new = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            for i, completion in enumerate(texts):
                row = test.iloc[start + i]
                m = LABEL.match(completion)
                exact = m.group(1) if m else None
                rows.append({
                    "id": int(row.id),
                    "text": row.text,
                    "gold": row.label,
                    "completion": completion.strip(),
                    "exact": exact,
                })
        exact_rows = [r for r in rows if r["exact"] in ("A", "B")]
        # A = OFF, B = NOT, matching the prompt.
        agreement = sum(
            (r["exact"] == "A" and r["gold"] == "OFF") or
            (r["exact"] == "B" and r["gold"] == "NOT")
            for r in exact_rows
        )
        report = {
            "model": model_key,
            "n": len(rows),
            "load_s": load_s,
            "prompt": "v2 zero-shot, assistant-turn `Cevap:` prefill",
            "max_new_tokens": args.max_new_tokens,
            "n_exact_ab": len(exact_rows),
            "n_other": len(rows) - len(exact_rows),
            "agreement": agreement,
            "agreement_rate": agreement / len(exact_rows) if exact_rows else None,
            "completions": rows,
        }
        path = os.path.join(args.out, f"{model_key}.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"{model_key}: {len(exact_rows)}/{len(rows)} exact A/B, "
              f"{agreement}/{len(exact_rows)} agree; saved {path}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
