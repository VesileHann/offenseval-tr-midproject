"""Fine-tuning arm: BERTurk (and XLM-R-base for Ablation A) on the shared subsets.

Settings are fixed before results (proposal box 4): 128 tokens, batch 16,
lr 2e-5 with 10% linear warm-up, class-weighted cross-entropy, the longer of
4 epochs or 400 updates, no early stopping. Run k trains on subset k with seed
42 + k. Dev is scored; test predictions are saved unscored until the freeze.
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import time

import numpy as np
import pandas as pd

from . import data
from .metrics import best_threshold, macro_f1

MODEL_IDS = {
    "berturk": "dbmdz/bert-base-turkish-cased",
    "xlmr-base": "FacebookAI/xlm-roberta-base",
}
MAX_LEN, BATCH, LR, WARMUP, EPOCHS, MIN_STEPS = 128, 16, 2e-5, 0.10, 4, 400
CV_FOLDS = 5


def _versions() -> dict:
    """Software versions of the current environment, stored in each run JSON."""
    import torch, transformers
    return {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__}


def _seed_all(seed: int) -> None:
    import torch
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _loader(tok, texts, labels, shuffle, gen):
    import transformers
    from torch.utils.data import DataLoader
    enc = tok(list(texts), truncation=True, max_length=MAX_LEN)
    rows = [{"input_ids": i, "attention_mask": a} for i, a in zip(enc["input_ids"], enc["attention_mask"])]
    if labels is not None:
        for row, label in zip(rows, labels):
            row["labels"] = int(label)
    return DataLoader(rows, batch_size=BATCH if shuffle else 128, shuffle=shuffle, generator=gen,
                      collate_fn=transformers.DataCollatorWithPadding(tok))


def _predict(model, tok, texts) -> np.ndarray:
    """P(OFF) for each text."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for batch in _loader(tok, texts, None, False, None):
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**{k: v.cuda() for k, v in batch.items()}).logits
            out.append(torch.softmax(logits.float(), -1)[:, 1].cpu())
    return torch.cat(out).numpy()


def _fit(model_key: str, train: pd.DataFrame, seed: int, smoke: bool = False):
    """Train one model and return it with the tokenizer, step count and timing."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    _seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_IDS[model_key])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_IDS[model_key], num_labels=2).cuda()
    y = (train.label == "OFF").astype(int).to_numpy()
    counts = np.bincount(y, minlength=2)
    weight = torch.tensor(len(y) / (2 * np.maximum(counts, 1)), dtype=torch.float).cuda()
    loader = _loader(tok, train.text, y, True, gen)
    steps = 20 if smoke else max(EPOCHS * len(loader), MIN_STEPS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler()
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    start, step = time.time(), 0
    model.train()
    while step < steps:
        for batch in loader:
            batch = {k: v.cuda() for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step >= steps:
                break
    return model, tok, {"steps": steps, "train_s": round(time.time() - start, 1),
                        "gpu": torch.cuda.get_device_name(0)}


def train_one(model_key: str, train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame,
              seed: int, smoke: bool = False) -> dict:
    """Train one run; return its record plus dev/test P(OFF)."""
    import torch

    model, tok, train_stats = _fit(model_key, train, seed, smoke)
    p_dev, p_test = _predict(model, tok, dev.text), _predict(model, tok, test.text)
    del model
    torch.cuda.empty_cache()
    return {**train_stats, "p_dev": p_dev, "p_test": p_test}


def _fold_indices(labels, n_splits: int = CV_FOLDS, seed: int = data.SEED):
    """Stratified K-fold indices; deterministic for a given seed."""
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(labels)
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                .split(np.zeros(len(y)), y))


def cv_threshold(model_key: str, sample: pd.DataFrame, seed: int,
                 folds: int = CV_FOLDS, smoke: bool = False) -> tuple[float, float, np.ndarray]:
    """Choose the decision threshold from out-of-fold P(OFF) on the training tweets.

    Each of the ``folds`` models is trained on the other folds and scores its
    held-out fold, so the threshold is selected on labels the model that produced
    the score did not see. The final model is still trained on all ``sample`` rows.
    """
    import torch

    y = (sample.label == "OFF").to_numpy()
    oof = np.full(len(sample), np.nan)
    for f, (tr_idx, va_idx) in enumerate(_fold_indices(y, folds, seed)):
        model, tok, _ = _fit(model_key, sample.iloc[tr_idx], seed * 100 + f, smoke)
        oof[va_idx] = _predict(model, tok, sample.text.iloc[va_idx])
        del model
        torch.cuda.empty_cache()
    if np.isnan(oof).any():
        raise RuntimeError("cross-validation left tweets without an out-of-fold score")
    threshold, oof_f1 = best_threshold(sample.label, oof)
    return float(threshold), float(oof_f1), oof


def update_threshold(model_key: str, size: int, run: int, train: pd.DataFrame,
                     dev: pd.DataFrame, test: pd.DataFrame, out_dir: str) -> None:
    """Recompute the CV threshold for a saved run and reuse its final-model scores.

    The final model is not retrained. This keeps the archived dev/test
    probabilities and changes only the decision rule that is being compared with
    the LLM threshold.
    """
    name = f"n{size}_run{run}"
    json_path = f"{out_dir}/{name}.json"
    dev_path = f"{out_dir}/{name}_dev_scores.csv"
    test_path = f"{out_dir}/{name}_test_scores.csv"
    for path in (json_path, dev_path, test_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    rec = json.load(open(json_path))
    dev_scores = pd.read_csv(dev_path)
    test_scores = pd.read_csv(test_path)
    if [str(x) for x in dev_scores.id] != [str(x) for x in dev.id]:
        raise ValueError(f"{dev_path} is not aligned with dev")
    if [str(x) for x in test_scores.id] != [str(x) for x in test.id]:
        raise ValueError(f"{test_path} is not aligned with test")
    sample = train[train.id.isin(set(data.subset(train, size, run).id))]
    t, cv_f1, oof = cv_threshold(model_key, sample, data.SEED + run)
    p_dev, p_test = dev_scores.score.to_numpy(), test_scores.score.to_numpy()
    new = record(model_key, size, run, dev, p_dev, threshold=t, threshold_method="cv",
                 cv_macro_f1=cv_f1, steps=rec.get("steps"), timing=rec.get("timing"),
                 versions=rec.get("versions"), cv_versions=_versions())
    save_run(out_dir, new, dev, p_dev, test, p_test)
    pd.DataFrame({"id": sample.id, "label": sample.label, "score": oof}).to_csv(
        f"{out_dir}/{name}_cv_oof.csv", index=False)
    print(f"{model_key} {name}: reused scores, cv threshold={t:.4f} "
          f"(oof macro-F1={cv_f1:.4f}, dev macro-F1={new['dev_macro_f1']:.4f})", flush=True)


def record(model_key: str, size: int, run: int, dev: pd.DataFrame, p_dev: np.ndarray,
           threshold: float = 0.5, threshold_method: str = "fixed",
           cv_macro_f1: float | None = None, **extra) -> dict:
    """Run JSON in the same shape as the LLM runs (see docs/RESULT_SCHEMA.md)."""
    # Same strict rule as metrics.best_threshold and the LLM arm: OFF if score > threshold.
    pred = p_dev > threshold
    y = (dev.label == "OFF").to_numpy()
    tp = int((y & pred).sum())
    rec = {
        "model": model_key, "hf_id": MODEL_IDS[model_key], "size": size, "run": run, "seed": data.SEED + run,
        "n_dev": len(dev), "threshold": float(threshold), "threshold_method": threshold_method,
        "dev_macro_f1": macro_f1(y, pred),
        "dev_off_precision": tp / max(int(pred.sum()), 1), "dev_off_recall": tp / int(y.sum()),
        "single_class": bool(pred.all() or not pred.any()), **extra,
    }
    if cv_macro_f1 is not None:
        rec["cv_macro_f1"] = float(cv_macro_f1)
    return rec


def save_run(out_dir: str, rec: dict, dev: pd.DataFrame, p_dev, test: pd.DataFrame, p_test) -> None:
    name = f"n{rec['size']}_run{rec['run']}"
    threshold = rec["threshold"]
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"id": dev.id, "label": dev.label, "score": p_dev,
                  "pred": np.where(p_dev > threshold, "OFF", "NOT")}).to_csv(f"{out_dir}/{name}_dev_scores.csv", index=False)
    pd.DataFrame({"id": test.id, "score": p_test,
                  "pred": np.where(p_test > threshold, "OFF", "NOT")}).to_csv(f"{out_dir}/{name}_test_scores.csv", index=False)
    with open(f"{out_dir}/{name}.json", "w") as f:
        json.dump(rec, f, indent=2)


def run(model_key: str, size: int, runs: list[int], train: pd.DataFrame, dev: pd.DataFrame,
        test: pd.DataFrame, out_dir: str, smoke: bool = False,
        threshold: str = "fixed", force: bool = False, reuse_scores: bool = False) -> None:
    """Train each run that has no saved JSON yet, so a lost session costs one run.

    threshold="cv" selects the decision threshold by cross-validation inside the
    training subset; "fixed" keeps the 0.5 rule used by the learning-curve runs. The final model is
    always trained on the full subset, so only its threshold changes.
    reuse_scores=True requires an existing run and changes only its threshold.
    """
    if threshold not in ("fixed", "cv"):
        raise ValueError(f"unknown threshold method: {threshold}")
    if reuse_scores and (smoke or threshold != "cv"):
        raise ValueError("reuse_scores requires threshold='cv' and no smoke run")
    for k in runs:
        name = f"n{size}_run{k}"
        if reuse_scores:
            update_threshold(model_key, size, k, train, dev, test, out_dir)
            continue
        if not smoke and not force and os.path.exists(f"{out_dir}/{name}.json"):
            print(f"skip {model_key} {name}", flush=True)
            continue
        # Same tweets as data.subset, kept in split order (the order the reported runs used).
        sample = train[train.id.isin(set(data.subset(train, size, k).id))]
        seed = data.SEED + k
        if threshold == "cv" and not smoke:
            t, cv_f1, oof = cv_threshold(model_key, sample, seed)
            print(f"{model_key} {name}: cv threshold={t:.4f} (oof macro-F1={cv_f1:.4f})", flush=True)
        else:
            t, cv_f1, oof = 0.5, None, None
        out = train_one(model_key, sample, dev, test, seed, smoke)
        rec = record(model_key, size, k, dev, out["p_dev"], threshold=t,
                     threshold_method=threshold if oof is not None else "fixed",
                     cv_macro_f1=cv_f1, steps=out["steps"],
                     timing={"train_s": out["train_s"], "gpu": out["gpu"]},
                     versions=_versions())
        if oof is not None:
            rec["cv_versions"] = rec["versions"].copy()
        print(f"{model_key} {name}: steps={rec['steps']} dev macro-F1={rec['dev_macro_f1']:.3f}", flush=True)
        if not smoke:
            save_run(out_dir, rec, dev, out["p_dev"], test, out["p_test"])
            if oof is not None:
                pd.DataFrame({"id": sample.id, "label": sample.label, "score": oof}).to_csv(
                    f"{out_dir}/{name}_cv_oof.csv", index=False)
