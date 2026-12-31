"""Local inference for the presentation, separate from the frozen evaluation."""

import json
import re
from pathlib import Path
from threading import Lock
from urllib.request import Request, urlopen

from offenseval_tr.finetune import MAX_LEN
from offenseval_tr.llm import INSTRUCTIONS, SYSTEM, select_examples

CHECKPOINT = Path(__file__).resolve().parents[1] / "runs/demo-berturk"
OLLAMA = "http://127.0.0.1:11434/api/"
TAGS = {"gemma": "gemma2:9b", "qwen": "qwen3:8b"}


def installed():
    try:
        with urlopen(OLLAMA + "tags", timeout=2) as response:
            return {model["name"] for model in json.load(response)["models"]}
    except (OSError, ValueError, KeyError):
        return set()


class Live:
    def __init__(self, sample, baseline):
        self.baseline = baseline
        self.lock = Lock()
        self.model = None
        if (CHECKPOINT / "model.safetensors").exists():
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            torch.set_num_threads(min(torch.get_num_threads(), 4))
            self.tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                CHECKPOINT
            ).eval()
        examples, _ = select_examples(sample, 1)
        self.prompt = INSTRUCTIONS + "".join(
            f"Tweet: {e['text']}\nCevap: {'A' if e['label'] == 'OFF' else 'B'}\n"
            for e in examples
        )

    def status(self):
        tags = installed()
        return {
            "berturk": self.model is not None,
            "baseline": True,
            **{key: tag in tags for key, tag in TAGS.items()},
        }

    def scores(self, texts):
        import torch

        with torch.inference_mode():
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
            )
            return self.model(**inputs).logits.softmax(-1)[:, 1].tolist()

    def explain(self, text, size=1):
        # Remove one contiguous span at a time, including overlapping pairs.
        if len(self.tokenizer.encode(text, truncation=False)) > MAX_LEN:
            return {
                "message": "Try a shorter comment. This one exceeds BERTurk’s 128-token limit."
            }
        words = list(re.finditer(r"\w+(?:['’]\w+)*", text))
        if not words:
            return {"message": "This comment has no words to remove."}
        if size == 2 and len(words) < 2:
            return {"message": "Word pairs need at least two words."}
        spans = [
            (words[i].start(), words[i + size - 1].end())
            for i in range(len(words) - size + 1)
        ]
        variants = [(text[:a] + text[b:]).strip() for a, b in spans]
        scores = []
        for start in range(0, len(variants), 8):
            scores.extend(self.scores(variants[start : start + 8]))
        return {
            "parts": [
                [text[:a], text[a:b], text[b:], score]
                for (a, b), score in zip(spans, scores, strict=True)
            ]
        }

    def predict(self, key, text):
        if key == "baseline":
            return {"label": self.baseline([text])[0]}
        if key == "berturk":
            p = self.scores([text])[0]
            return {"label": "OFF" if p > 0.5 else "NOT", "score": p}
        messages = []
        if key == "qwen":
            messages.append({"role": "system", "content": SYSTEM})
        messages.append(
            {"role": "user", "content": self.prompt + f"Tweet: {text}\nCevap:"}
        )
        body = {
            "model": TAGS[key],
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_predict": 12, "num_ctx": 2048},
            "format": {"type": "string", "enum": ["A", "B"]},
        }
        if key == "qwen":
            body["think"] = False
        request = Request(
            OLLAMA + "chat",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        # Load one LLM at a time on the presentation GPU.
        with self.lock, urlopen(request, timeout=300) as response:
            choice = json.loads(json.load(response)["message"]["content"])
            return {"label": {"A": "OFF", "B": "NOT"}[choice]}

    def activate(self, key):
        """Release the other demo model before asking Ollama to reserve VRAM."""
        import time

        def residents():
            with urlopen(OLLAMA + "ps", timeout=5) as response:
                return {model["name"] for model in json.load(response)["models"]}

        def generate(tag, duration):
            body = {
                "model": tag,
                "stream": False,
                "keep_alive": duration,
                "options": {"num_ctx": 2048},
            }
            request = Request(
                OLLAMA + "generate",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=300) as response:
                if not json.load(response).get("done"):
                    raise RuntimeError("Ollama did not finish loading or unloading")

        with self.lock:
            target = TAGS[key]
            others = (set(TAGS.values()) - {target}) & residents()
            for tag in others:
                generate(tag, 0)
            deadline = time.monotonic() + 30
            while others and others & residents():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Previous model is still resident")
                time.sleep(0.5)
            generate(target, "30m")
            if target not in residents():
                raise RuntimeError("Model unavailable after loading")
