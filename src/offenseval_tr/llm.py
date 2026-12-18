"""Few-shot scoring and threshold calibration for open decoder LLMs.

The model never writes a free answer. We read log P(A) - log P(B) at the first
option-bearing token, where A = saldırgan (offensive) and B = saldırgan değil.
The archived v2 scorer uses only the first token; the v3 scorer follows a short
greedy prefix until the A/B options carry enough probability.
"""
from __future__ import annotations

import contextlib
import math
import os
import time
import warnings

import numpy as np

from .metrics import best_threshold, macro_f1

MODEL_IDS = {
    "qwen3-8b": "Qwen/Qwen3-8B",
    "gemma-2-9b": "google/gemma-2-9b-it",
    "qwen3-14b": "Qwen/Qwen3-14B",
    "gemma-4-12b": "google/gemma-4-12B-it",
    "gemma-4-26b-a4b": "google/gemma-4-26B-A4B-it",
}

INSTRUCTIONS = (
    "Aşağıdaki tweetleri saldırgan (A) veya saldırgan değil (B) olarak sınıflandır.\n"
    "Örnekler:\n"
)

# Ablation B: English task instruction with the same Turkish tweets, example
# order, Cevap answer cue and threshold method as the main prompt.
INSTRUCTIONS_EN = (
    "Classify the following tweets as offensive (A) or not offensive (B).\n"
    "Examples:\n"
)

SYSTEM = (
    "Sen bir Türkçe tweet sınıflandırıcısısın. Her tweet için iki seçenekten birini seç: "
    "A) saldırgan, B) saldırgan değil. Saldırgan: bir kişiye, gruba veya kuruma yönelik hakaret, "
    "aşağılama, tehdit veya nefret içeren ifade. Saldırgan değil: kimseye yönelmeyen, sadece bir "
    "duruma tepki gösteren veya bir sözü alıntılayan ifade. Yalnızca A veya B yaz."
)


def make_prompt(tok, tweet: str, examples: list[dict], prefill: bool = False,
                order_seed: int | None = None, answer_prefix: str = "Cevap:",
                use_system: bool = False, instruction_language: str = "tr") -> str:
    """Build the chat prompt.

    v1 (archived): "Cevap:" is the last line of the user turn and the model's
    turn starts empty.
    v2 (prefill=True): the user turn ends with the tweet, and "Cevap:" is written
    at the start of the assistant turn, so the next token is the answer itself.
    order_seed shuffles the order of the examples (v1 keeps 4 OFF, then 4 NOT).
    """
    if instruction_language not in ("tr", "en"):
        raise ValueError(f"unknown instruction language: {instruction_language}")
    examples = list(examples)
    if order_seed is not None:
        import random
        random.Random(order_seed).shuffle(examples)
    parts = [INSTRUCTIONS_EN if instruction_language == "en" else INSTRUCTIONS]
    for ex in examples:
        answer = "A" if ex["label"] == "OFF" else "B"
        parts.append(f"Tweet: {ex['text']}\nCevap: {answer}\n")
    parts.append(f"Tweet: {tweet}" if prefill else f"Tweet: {tweet}\nCevap:")
    messages = []
    if use_system:
        messages.append({"role": "system", "content": SYSTEM})
    messages.append({"role": "user", "content": "".join(parts)})
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if tok.chat_template and "enable_thinking" in tok.chat_template:
        kwargs["enable_thinking"] = False
    prompt = tok.apply_chat_template(messages, **kwargs)
    if not prefill:
        return prompt
    # v2 tokenizes with add_special_tokens=False. Most chat templates already
    # contain their BOS token; add one only when the template omitted it, so the
    # prompt never gets two BOS tokens and is never left without one.
    if tok.bos_token is not None and not prompt.startswith(tok.bos_token):
        prompt = tok.bos_token + prompt
    return prompt + answer_prefix


def option_ids(tok, variants: bool = False) -> dict[str, list[int]]:
    """Token ids that count as answer A or B.

    v1: only the first token of the bare letter ("A").
    v2 (variants=True): also the space-prefixed form (" A", i.e. "▁A" in
    SentencePiece vocabularies); duplicates are removed.
    """
    out = {}
    for opt in ("A", "B"):
        forms = [opt, " " + opt] if variants else [opt]
        out[opt] = sorted({tok.encode(f, add_special_tokens=False)[0] for f in forms})
    return out


def select_examples(train_subset, k: int) -> tuple[list[dict], list[str]]:
    """4 offensive + 4 non-offensive examples, deterministic per run k."""
    examples, ids = [], []
    for j, label in enumerate(("OFF", "NOT")):
        pool = train_subset[train_subset.label == label].sample(
            n=4, random_state=42 + 100 * k + j)
        ids += list(pool.id)
        examples += [{"text": t, "label": l} for t, l in zip(pool.text, pool.label)]
    return examples, ids


def load_model(key: str, token: str | None = None):
    """Load a 4-bit NF4 model. Gemma 4 uses the multimodal auto class."""
    import torch
    from transformers import (AutoModelForCausalLM, AutoModelForMultimodalLM,
                              AutoProcessor, AutoTokenizer, BitsAndBytesConfig)

    model_id = MODEL_IDS[key]
    is_gemma4 = key.startswith("gemma-4")
    if is_gemma4:
        processor = AutoProcessor.from_pretrained(model_id, token=token)
        tok = processor.tokenizer
    else:
        tok = AutoTokenizer.from_pretrained(model_id, token=token)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # is_bf16_supported() can report True on pre-Ampere cards where bf16 is not
    # native (e.g. T4, compute capability 7.5); 4-bit bf16 compute there is
    # emulated and an order of magnitude slower.
    bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    cls = AutoModelForMultimodalLM if is_gemma4 else AutoModelForCausalLM
    device_map = {"": 0} if is_gemma4 else "auto"
    start = time.time()
    # Gemma-4-26B-A4B stores its MoE experts in custom 3-D parameters that
    # bitsandbytes leaves in bf16 (~46 GB). Pack those parameters in NF4 while
    # loading so the model fits on an L4.
    quant_context = contextlib.nullcontext()
    if key == "gemma-4-26b-a4b":
        from .moe_quant import gemma4_moe_expert_quantization
        quant_context = gemma4_moe_expert_quantization()
    with quant_context:
        model = cls.from_pretrained(model_id, quantization_config=quant,
                                    device_map=device_map, token=token)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return model, tok, time.time() - start


def _output_head(model):
    """Return the language-model output head, including multimodal wrappers."""
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if getter is not None else None
    if head is None and hasattr(model, "named_modules"):
        for name, module in model.named_modules():
            if name.endswith("lm_head") and hasattr(module, "weight"):
                return module
    return head


def _fp32_option_logits(model, hidden, idx):
    """Logits of the given vocabulary rows, computed in fp32 from the final hidden state.

    Returns None when the output head cannot be used directly (quantized 4-bit
    head, offloaded head, or no head); the caller then falls back to the model's
    own logits so the run still produces scores instead of crashing.
    """
    import torch
    head = _output_head(model)
    w = getattr(head, "weight", None)
    if w is None or getattr(w, "quant_state", None) is not None or not w.is_floating_point():
        return None
    if w.device != hidden.device:
        return None
    w = w[idx].float()
    logits = hidden.float() @ w.T
    if getattr(head, "bias", None) is not None:
        logits = logits + head.bias[idx].float()
    cap = getattr(getattr(model, "config", None), "final_logit_softcapping", None)
    if cap is None and hasattr(model.config, "text_config"):
        cap = getattr(model.config.text_config, "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return logits


def _forward_option_step(model, input_ids, attention_mask, ids, fp32: bool,
                         head):
    """Return option scores, option mass and full last-position logits.

    The optional output-head hook avoids materialising the full vocabulary for
    all prompt tokens; it slices the head input to the last position and lets
    the model's own head compute only that row. ``full`` is always the model's
    last-position logits, used both for the softmax normaliser and for choosing
    the next prefix token in multi-token scoring.
    """
    import torch

    all_ids = ids["A"] + ids["B"]
    n_a = len(ids["A"])
    captured = {}
    handle = None
    if fp32 and head is not None:
        def _capture_and_slice(module, args):
            if not args:
                return None
            hidden = args[0]
            captured["hidden"] = hidden
            if hidden.dim() == 3:
                return (hidden[:, -1:, :],) + tuple(args[1:])
            return None
        handle = head.register_forward_pre_hook(_capture_and_slice)
    try:
        with torch.inference_mode():
            out = model(input_ids=input_ids, attention_mask=attention_mask,
                        output_hidden_states=fp32 and head is None)
            logits = out.logits
            if logits.dim() == 3:
                full = logits[:, -1, :].float()
            else:  # some test doubles and wrapped heads return [batch, vocab]
                full = logits.float()
    finally:
        if handle is not None:
            handle.remove()

    hidden = captured.get("hidden")
    if hidden is None and fp32:
        states = getattr(out, "hidden_states", None)
        hidden = states[-1] if states is not None else None
    if hidden is not None:
        if hidden.dim() == 2:
            hidden = hidden[:, None, :]
        hidden = hidden[:, -1, :]

    if hidden is not None:
        with torch.inference_mode():
            opt = _fp32_option_logits(model, hidden, all_ids)
    else:
        opt = None
    fp32_fallback = False
    fp32_check = None
    if opt is None:
        opt = full[:, all_ids]
        fp32_fallback = fp32
    else:
        fp32_check = float((opt - full[:, all_ids]).abs().max().item())

    logz = torch.logsumexp(full, dim=-1, keepdim=True)
    log_mass = torch.logsumexp(opt - logz, dim=-1)
    a = torch.logsumexp(opt[:, :n_a], dim=-1)
    b = torch.logsumexp(opt[:, n_a:], dim=-1)
    return (a - b).cpu().tolist(), log_mass.cpu().tolist(), full, fp32_check, fp32_fallback


def score_texts_multi(model, tok, texts, ids, batch: int = 8,
                      max_answer_tokens: int = 8,
                      answer_mass_threshold: float = 0.5,
                      fp32: bool = True):
    """Score the first option-bearing token after up to K prefix tokens.

    A model can put Markdown emphasis, punctuation or an answer cue before the
    actual A/B token. At each step we compute the option mass at the current
    last position. If it is below ``answer_mass_threshold``, we append the
    model's most likely token and try again. The first step whose A/B mass is
    at least the threshold, or whose most likely token is already A/B, supplies
    the score. If no step qualifies, the step with the highest option mass is
    used and the low mass remains visible in the result CSV.
    """
    import torch

    if max_answer_tokens < 1:
        raise ValueError("max_answer_tokens must be positive")
    head = _output_head(model) if fp32 else None
    option_set = set(ids["A"] + ids["B"])
    out_scores = [0.0] * len(texts)
    initial_scores = [0.0] * len(texts)
    out_mass = [0.0] * len(texts)
    out_pos = [0] * len(texts)
    out_prefix = [""] * len(texts)
    scored = [False] * len(texts)
    fp32_check = None
    fp32_fallback = False
    n_tokens = 0
    start = time.time()

    for offset in range(0, len(texts), batch):
        chunk = texts[offset:offset + batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048, add_special_tokens=not fp32).to(model.device)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        active = list(range(offset, offset + len(chunk)))
        prefix_ids = {row: [] for row in active}
        best = {}  # original row -> (option mass, score, step, prefix ids)
        for step in range(max_answer_tokens):
            if not active:
                break
            step_scores, step_mass, full, check, fallback = _forward_option_step(
                model, input_ids, attention_mask, ids, fp32, head)
            n_tokens += int(input_ids.numel())
            fp32_fallback = fp32_fallback or fallback
            if check is not None and (fp32_check is None or check > fp32_check):
                fp32_check = check

            done = []
            for local, row in enumerate(active):
                log_mass = float(step_mass[local])
                mass = math.exp(log_mass) if log_mass > -math.inf else 0.0
                score = float(step_scores[local])
                if step == 0:
                    initial_scores[row] = score
                top_id = int(full[local].argmax())
                previous = best.get(row)
                if previous is None or log_mass > previous[0]:
                    best[row] = (log_mass, score, step, list(prefix_ids[row]))
                # If the model's top token is already A/B, accept that position
                # even when the combined option mass is below the global
                # threshold; appending an option token and scoring again would
                # condition on an answer that has already been emitted.
                if mass >= answer_mass_threshold or top_id in option_set:
                    out_scores[row] = score
                    out_mass[row] = log_mass
                    out_pos[row] = step
                    out_prefix[row] = tok.decode(prefix_ids[row], skip_special_tokens=True).strip()
                    scored[row] = True
                    done.append(local)

            if step == max_answer_tokens - 1:
                break
            keep = [local for local in range(len(active)) if local not in done]
            if not keep:
                break
            next_ids = full.argmax(dim=-1)
            input_ids = torch.cat([input_ids[keep], next_ids[keep, None]], dim=1)
            attention_mask = torch.cat(
                [attention_mask[keep],
                 torch.ones((len(keep), 1), dtype=attention_mask.dtype, device=attention_mask.device)],
                dim=1)
            for local in keep:
                prefix_ids[active[local]].append(int(next_ids[local]))
            active = [active[local] for local in keep]

        for row in range(offset, offset + len(chunk)):
            if not scored[row] and row in best:
                log_mass, score, step, prefix = best[row]
                out_scores[row] = score
                out_mass[row] = log_mass
                out_pos[row] = step
                out_prefix[row] = tok.decode(prefix, skip_special_tokens=True).strip()

    return out_scores, {
        "seconds": time.time() - start,
        "tokens": n_tokens,
        "log_mass": out_mass,
        "answer_positions": out_pos,
        "initial_scores": initial_scores,
        "answer_prefixes": out_prefix,
        "max_answer_tokens": max_answer_tokens,
        "answer_mass_threshold": answer_mass_threshold,
        "fp32_check_max_diff": fp32_check,
        "fp32_fallback": fp32_fallback,
    }


def score_texts(model, tok, texts, ids, batch: int = 8, fp32: bool = False):
    """Return scores and a timing dict.

    score = log P(A) - log P(B), where each side sums over its token variants.
    v1: computed from the model's output logits (bf16/fp16 precision); the
    tokenizer adds its special tokens again, so templates that already start with
    <bos> (Gemma) get a second <bos>.
    v2 (fp32=True): the option logits are recomputed in fp32 from the last hidden
    state, and log(P(A) + P(B)) under the full-vocabulary softmax is also returned,
    so that runs in which the options get almost no probability can be detected.
    The prompt is tokenized without adding special tokens a second time.
    """
    import torch

    scores, mass, n_tokens = [], [], 0
    all_ids = ids["A"] + ids["B"]
    n_a = len(ids["A"])
    fp32_check = None
    head = _output_head(model) if fp32 else None
    start = time.time()
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048, add_special_tokens=not fp32).to(model.device)
        n_tokens += int(enc["input_ids"].numel())
        captured = {}
        handle = None
        if fp32 and head is not None:
            # Capture the head's input (the final normed hidden state) instead of
            # asking for every layer's hidden state, and let the head compute only
            # the last position: the full [batch, seq, vocab] logits are otherwise
            # the largest tensor in a few-shot pass.
            def _capture_and_slice(module, args):
                if not args:
                    return None
                hidden = args[0]
                captured["hidden"] = hidden
                if hidden.dim() == 3:
                    return (hidden[:, -1:, :],) + tuple(args[1:])
                return None
            handle = head.register_forward_pre_hook(_capture_and_slice)
        try:
            with torch.inference_mode():
                out = model(**enc, output_hidden_states=fp32 and head is None)
                logits = out.logits
                full = (logits[:, -1, :] if logits.dim() == 3 else logits).float()
        finally:
            if handle is not None:
                handle.remove()
        if fp32:
            hidden = captured.get("hidden")
            if hidden is None:
                states = getattr(out, "hidden_states", None)
                hidden = states[-1] if states is not None else None
            if hidden is not None:
                if hidden.dim() == 2:
                    hidden = hidden[:, None, :]
                hidden = hidden[:, -1, :]
            if hidden is not None:
                with torch.inference_mode():
                    opt = _fp32_option_logits(model, hidden, all_ids)
            else:
                opt = None
            if opt is None:
                opt = full[:, all_ids]
                if i == 0:
                    warnings.warn(
                        "output head is quantized/offloaded; v2 option logits fall back "
                        "to the model's own precision", RuntimeWarning)
            else:
                if i == 0:  # the fp32 recomputation must agree with the model's own logits
                    diff = (opt - full[:, all_ids]).abs().max().item()
                    fp32_check = float(diff)
                    if diff > 1.0:
                        raise RuntimeError(
                            f"fp32 option logits differ from model logits by {diff:.3f}; "
                            "check that the captured hidden state is the final normed state")
                    if diff > 0.25:
                        warnings.warn(
                            f"fp32 option logits differ from model logits by {diff:.3f}", RuntimeWarning)
            logz = torch.logsumexp(full, dim=-1, keepdim=True)
            mass.extend(torch.logsumexp(opt - logz, dim=-1).cpu().tolist())
        else:
            opt = full[:, all_ids]
        a = torch.logsumexp(opt[:, :n_a], dim=-1)
        b = torch.logsumexp(opt[:, n_a:], dim=-1)
        scores.extend((a - b).cpu().tolist())
    seconds = time.time() - start
    return scores, {"seconds": seconds, "tokens": n_tokens, "log_mass": mass,
                    "fp32_check_max_diff": fp32_check}


def _mass_summary(log_mass) -> dict:
    m = np.asarray(log_mass, dtype=float)
    return {"median_log": float(np.median(m)),
            "share_below_0.5": float(np.mean(np.exp(m) < 0.5))}


def _position_summary(positions) -> dict:
    values, counts = np.unique(np.asarray(positions, dtype=int), return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def run(model_key: str, train, dev, out_dir: str, mode: str = "fewshot",
        runs: int = 3, batch: int = 8, token: str | None = None, start_run: int = 1,
        scoring: str = "v2", shuffle: bool = False, instruction_language: str = "tr",
        max_answer_tokens: int = 8, answer_mass_threshold: float = 0.5):
    """Run zero-shot or few-shot calibration and write one JSON per run."""
    import json

    if scoring not in ("v1", "v2", "v3"):
        raise ValueError(f"unknown scoring version: {scoring}")
    if instruction_language not in ("tr", "en"):
        raise ValueError(f"unknown instruction language: {instruction_language}")
    os.makedirs(out_dir, exist_ok=True)
    model, tok, load_s = load_model(model_key, token)
    v3 = scoring == "v3"
    v2 = scoring in ("v2", "v3")
    ids = option_ids(tok, variants=v2)
    answer_prefix = "Cevap:"
    # Qwen3 otherwise starts its answer with Markdown "**" and the option mass
    # collapses; the system instruction keeps the first token on A/B. v3 can
    # recover from that prefix, but keeping the scaffold makes v2 and v3
    # comparable and follows the validated final prompt.
    use_system = v2 and model_key.startswith("qwen3")
    for k in range(start_run, runs + 1):
        seed = (4200 + k) if shuffle else None
        if mode == "fewshot":
            from .data import subset
            tr = subset(train, 750, k).reset_index(drop=True)
            examples, ex_ids = select_examples(tr, k)
            cal = tr[~tr.id.isin(ex_ids)].reset_index(drop=True)
            assert len(cal) == 742
            cal_prompts = [make_prompt(tok, t, examples, v2, seed, answer_prefix, use_system, instruction_language)
                           for t in cal.text]
            dev_prompts = [make_prompt(tok, t, examples, v2, seed, answer_prefix, use_system, instruction_language)
                           for t in dev.text]
            if v3:
                cal_scores, cal_time = score_texts_multi(
                    model, tok, cal_prompts, ids, batch,
                    max_answer_tokens=max_answer_tokens,
                    answer_mass_threshold=answer_mass_threshold, fp32=True)
            else:
                cal_scores, cal_time = score_texts(model, tok, cal_prompts, ids, batch, v2)
            threshold, cal_f1 = best_threshold(cal.label, cal_scores)
        else:
            cal, cal_scores, cal_time, cal_f1 = None, [], {"seconds": 0, "tokens": 0, "log_mass": []}, None
            threshold = 0.0
            dev_prompts = [make_prompt(tok, t, [], v2, None, answer_prefix, use_system, instruction_language)
                           for t in dev.text]
        if v3:
            dev_scores, dev_time = score_texts_multi(
                model, tok, dev_prompts, ids, batch,
                max_answer_tokens=max_answer_tokens,
                answer_mass_threshold=answer_mass_threshold, fp32=True)
        else:
            dev_scores, dev_time = score_texts(model, tok, dev_prompts, ids, batch, v2)
        pred = ["OFF" if s > threshold else "NOT" for s in dev_scores]
        f1 = macro_f1(dev.label, pred)
        import torch
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        result = {
            "model": model_key, "mode": mode, "run": k, "n_dev": len(dev),
            "scoring": scoring, "shuffled_examples": shuffle,
            "example_order_seed": seed, "answer_prefix": answer_prefix,
            "use_system": use_system, "instruction_language": instruction_language,
            "option_ids": ids,
            "threshold": threshold, "cal_macro_f1": cal_f1, "dev_macro_f1": f1,
            "timing": {
                "load_s": load_s, "cal_s": cal_time["seconds"], "dev_s": dev_time["seconds"],
                "cal_tokens": cal_time["tokens"], "dev_tokens": dev_time["tokens"],
                "dev_tweets_per_s": len(dev) / dev_time["seconds"],
                "dev_tokens_per_s": dev_time["tokens"] / dev_time["seconds"],
                "peak_vram_gb": peak,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "batch": batch,
            },
            "dev_pred": dict(zip(dev.id, pred)),
        }
        if v3:
            result["answer_mass_threshold"] = answer_mass_threshold
            result["max_answer_tokens"] = max_answer_tokens
            result["dev_answer_positions"] = _position_summary(dev_time["answer_positions"])
            if cal is not None:
                result["cal_answer_positions"] = _position_summary(cal_time["answer_positions"])
        for name, timing in (("cal", cal_time), ("dev", dev_time)):
            if timing.get("fp32_check_max_diff") is not None:
                result["timing"][f"{name}_fp32_check_max_diff"] = timing["fp32_check_max_diff"]
            if v3 and timing.get("fp32_fallback"):
                result["timing"][f"{name}_fp32_fallback"] = True
        if v2:
            result["dev_option_mass"] = _mass_summary(dev_time["log_mass"])
            if cal is not None:
                result["cal_option_mass"] = _mass_summary(cal_time["log_mass"])
        # out_dir already identifies the model; keep the schema's run names.
        tag_parts = []
        if scoring != "v1":
            tag_parts.append(scoring)
        if shuffle:
            tag_parts.append("shuf")
        if instruction_language != "tr":
            tag_parts.append(instruction_language)
        tag = "_" + "_".join(tag_parts) if tag_parts else ""
        stem = os.path.join(out_dir, f"{mode}{tag}_run{k}")
        with open(stem + ".json", "w") as f:
            json.dump(result, f, indent=2)
        import pandas as pd
        dev_df = pd.DataFrame({"id": dev.id, "label": dev.label, "score": dev_scores, "pred": pred})
        if v2:
            dev_df["log_option_mass"] = dev_time["log_mass"]
        if v3:
            dev_df["answer_position"] = dev_time["answer_positions"]
            dev_df["initial_score"] = dev_time["initial_scores"]
            dev_df["answer_prefix"] = dev_time["answer_prefixes"]
        dev_df.to_csv(stem + "_dev_scores.csv", index=False)
        if cal is not None:
            cal_df = pd.DataFrame({"id": cal.id, "label": cal.label, "score": cal_scores})
            if v2:
                cal_df["log_option_mass"] = cal_time["log_mass"]
            if v3:
                cal_df["answer_position"] = cal_time["answer_positions"]
                cal_df["initial_score"] = cal_time["initial_scores"]
                cal_df["answer_prefix"] = cal_time["answer_prefixes"]
            cal_df.to_csv(stem + "_cal_scores.csv", index=False)
        print(f"{model_key} {mode} run {k}: dev={f1:.4f} threshold={threshold:.3f}", flush=True)
