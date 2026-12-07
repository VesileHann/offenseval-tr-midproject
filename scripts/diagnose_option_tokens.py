"""Check whether the answer letters get probability mass (Gemma-2-9B anomaly).

For the first N calibration prompts of run 1, print the 10 most likely next tokens
and P(A) + P(B) under the v1 prompt (Cevap: in the user turn) and the v2 prompt
(Cevap: in the assistant turn), for the bare and the space-prefixed letters.

Usage: uv run python scripts/diagnose_option_tokens.py --model gemma-2-9b --n 20
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from offenseval_tr import data, llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="results/diagnostics")
    ap.add_argument("--zip", default="offenseval2020-turkish.zip")
    args = ap.parse_args()
    train, _dev = data.make_splits(data.load(args.zip)["train"])
    tr = data.subset(train, 750, 1).reset_index(drop=True)
    examples, ex_ids = llm.select_examples(tr, 1)
    cal = tr[~tr.id.isin(ex_ids)].reset_index(drop=True).head(args.n)
    model, tok, _ = llm.load_model(args.model, os.environ.get("HF_TOKEN"))
    forms = {f: tok.encode(f, add_special_tokens=False)[0] for f in ["A", " A", "B", " B"]}
    report = {"model": args.model, "option_tokens": {f: [i, tok.convert_ids_to_tokens(i)] for f, i in forms.items()}, "prompts": []}
    for version, prefill, add_special in [("v1", False, True), ("v2", True, False)]:
        for text, label in zip(cal.text, cal.label):
            prompt = llm.make_prompt(tok, text, examples, prefill=prefill)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=add_special).to(model.device)
            with torch.inference_mode():
                logp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1)
            top = torch.topk(logp, 10)
            p = {f: float(logp[i].exp()) for f, i in forms.items()}
            report["prompts"].append({
                "version": version, "label": label,
                "n_bos": int((enc["input_ids"][0] == tok.bos_token_id).sum()) if tok.bos_token_id is not None else None,
                "top10": [[tok.convert_ids_to_tokens(int(i)), round(float(v.exp()), 4)] for v, i in zip(top.values, top.indices)],
                "p_options": p, "mass_bare": p["A"] + p["B"], "mass_all": sum(p.values()),
            })
    for version in ("v1", "v2"):
        rows = [r for r in report["prompts"] if r["version"] == version]
        print(version, "mean P(A)+P(B) bare:", round(sum(r["mass_bare"] for r in rows) / len(rows), 4),
              "| with space variants:", round(sum(r["mass_all"] for r in rows) / len(rows), 4),
              "| <bos> count:", rows[0]["n_bos"], "| top-3 of first prompt:", rows[0]["top10"][:3])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"option_tokens_{args.model}.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
