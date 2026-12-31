"""Save a local demo classifier using the project's first 750-label subset."""

from pathlib import Path

from offenseval_tr.data import SEED, load, make_splits, subset
from offenseval_tr.finetune import _fit

root = Path(__file__).resolve().parents[1]
train, _ = make_splits(load(root / "offenseval2020-turkish.zip")["train"])
model, tokenizer, stats = _fit("berturk", subset(train, 750, 1), SEED + 1)
out = root / "runs" / "demo-berturk"
tokenizer.save_pretrained(out)
model.save_pretrained(out)
print(out, stats)
