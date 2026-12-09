"""Check whether the answer letters get probability mass (Gemma-2-9B anomaly).

For the first N calibration prompts of run 1, print the 10 most likely next tokens
and P(A) + P(B) under the v1 prompt (Cevap: in the user turn) and the v2 prompt
(Cevap: in the assistant turn), for the bare and the space-prefixed letters.
This inspects the first position only; use scripts/run_llm.py --scoring v3 to
exercise the multi-token fallback.

Usage: uv run python scripts/diagnose_option_tokens.py --model gemma-2-9b --n 20
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from offenseval_tr import data, llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--answer-prefix", default="Cevap:")
    ap.add_argument("--use-system", action="store_true")
    ap.add_argument("--out", default="results/diagnostics")
    ap.add_argument("--zip", default="offenseval2020-turkish.zip")
    args = ap.parse_args()
    train, _dev = data.make_splits(data.load(args.zip)["train"])
    tr = data.subset(train, 750, 1).reset_index(drop=True)
    examples, ex_ids = llm.select_examples(tr, 1)
    cal = tr[~tr.id.isin(ex_ids)].reset_index(drop=True).head(args.n)
    model, tok, _ = llm.load_model(args.model, os.environ.get("HF_TOKEN"))
    forms = {f: tok.encode(f, add_special_tokens=False)[0] for f in ["A", " A", "B", " B"]}
    unique_ids = sorted(set(forms.values()))
    bare_ids = sorted({forms["A"], forms["B"]})
    report = {"model": args.model,
              "option_tokens": {f: [i, tok.convert_ids_to_tokens(i)] for f, i in forms.items()},
              "prompts": []}
    for version, prefill, add_special in [("v1", False, True), ("v2", True, False)]:
        for text, label in zip(cal.text, cal.label):
            prompt = llm.make_prompt(tok, text, examples, prefill=prefill,
                                     answer_prefix=args.answer_prefix,
                                     use_system=args.use_system)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=add_special).to(model.device)
            with torch.inference_mode():
                out = model(**enc, output_hidden_states=(version == "v2"))
                full = out.logits[0, -1].float()
                logp = torch.log_softmax(full, -1)
                # For v2, score exactly the logits the run scores: fp32 recomputation
                # of the option rows, normalized by the full-vocabulary log-sum-exp.
                id_logp = {i: float(logp[i]) for i in unique_ids}
                fp32_check = None
                if version == "v2":
                    opt = llm._fp32_option_logits(
                        model, out.hidden_states[-1][:, -1, :], unique_ids)
                    if opt is not None:
                        fp32_check = float((opt[0] - full[unique_ids]).abs().max())
                        logz = torch.logsumexp(full, -1)
                        id_logp = {i: float(opt[0, j] - logz) for j, i in enumerate(unique_ids)}
            top = torch.topk(logp, 10)
            p = {f: math.exp(id_logp[i]) for f, i in forms.items()}
            report["prompts"].append({
                "version": version, "label": label,
                "n_bos": int((enc["input_ids"][0] == tok.bos_token_id).sum()) if tok.bos_token_id is not None else None,
                "fp32_check_max_diff": fp32_check,
                "top10": [[tok.convert_ids_to_tokens(int(i)), round(float(v.exp()), 4)] for v, i in zip(top.values, top.indices)],
                "p_options": p,
                "mass_bare": sum(math.exp(id_logp[i]) for i in bare_ids),
                "mass_all": sum(math.exp(id_logp[i]) for i in unique_ids),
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
