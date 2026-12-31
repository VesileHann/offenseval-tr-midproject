"""In-memory forum for the OffensEval-TR presentation."""

import argparse
import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean, stdev
from threading import Lock

from live import TAGS, Live

from offenseval_tr.baselines import tfidf_lr
from offenseval_tr.data import load, make_splits, subset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXAMPLES = [
    ("Mert Kaya", "Bu trafikte hâlâ arabayla işe gidenler tam bir salak!"),
    (
        "Elif Yılmaz",
        "Vapurda çay içip martıları izlemek… İstanbul’un en güzel yanı bence. 🫶",
    ),
]


def results():
    folder = ROOT / "results"
    groups = json.loads((folder / "test_summary.json").read_text())["groups"]
    lr = json.loads((folder / "baseline/test_curve.json").read_text())["curve"]["750"]
    return {
        "baseline": {"mean": mean(lr), "sd": stdev(lr), "n_runs": len(lr)},
        "berturk": groups["berturk_750"],
        "gemma": groups["gemma-2-9b_fewshot_v2"],
        "qwen": groups["qwen3-8b_fewshot_v2"],
    }


class Forum:
    def __init__(self, live, llm):
        self.live = live
        self.models = live.status()
        self.available = [key for key in TAGS if self.models[key]]
        self.loading = False
        self.failed = False
        self.paused = []
        if llm == "auto":
            llm = "qwen" if self.models["qwen"] else "gemma"
        for key in TAGS:
            if llm not in ("both", key):
                if self.models[key]:
                    self.paused.append(key)
                self.models[key] = False
        self.posts = []
        self.waiting = []
        self.loaded = "gemma"
        self.running = False
        self.lock = Lock()
        self.explaining = Lock()
        self.fast = ThreadPoolExecutor(max_workers=1)
        self.slow = ThreadPoolExecutor(max_workers=1)
        self.results = results()
        self.pending = 0
        self.selected = llm if llm in self.available else None
        if self.selected:
            self.loading = True
            self.slow.submit(self.activate, self.selected, None)

    def switch(self, key):
        with self.lock:
            if (
                not self.selected
                or key not in self.available
                or self.loading
                or self.pending
            ):
                return False
            if key == self.selected and not self.failed:
                return True
            self.selected = key
            self.paused = [item for item in self.available if item != key]
            for item in TAGS:
                self.models[item] = item == key
            self.loading = True
            self.failed = False
            latest = self.posts[0] if self.posts else None
            if latest and latest["predictions"].get(key, {}).get("label"):
                latest = None
            if latest:
                latest["predictions"].pop(key, None)
                if key not in latest["targets"]:
                    latest["targets"].append(key)
            self.slow.submit(self.activate, key, latest)
            return True

    def activate(self, key, latest):
        # The same single worker handles switches and inference. Posts submitted
        # during a switch queue behind the warm-up, while CPU predictions run.
        try:
            self.live.activate(key)
        except Exception as exc:  # noqa: BLE001 - an unavailable LLM must not stop the forum
            print(f"Could not load {key}: {exc}", flush=True)
            with self.lock:
                self.failed = True
        if latest:
            self.classify([latest], [key])
        with self.lock:
            self.loading = False

    def add(self, name, text, example=False):
        with self.lock:
            if self.pending >= 20:
                return False
            post = {
                "name": name,
                "text": text,
                "example": example,
                "created": time.time(),
                "predictions": {},
                "targets": [key for key, enabled in self.models.items() if enabled],
            }
            self.posts.insert(0, post)
            del self.posts[100:]
            self.pending += 1
            self.fast.submit(self.classify, [post], ["baseline", "berturk"])
            self.waiting.append(post)
            if not self.running:
                self.running = True
                self.slow.submit(self.drain)
            return True

    def drain(self):
        # Reuse the resident Ollama model before switching on a small GPU.
        while True:
            with self.lock:
                if not self.waiting:
                    self.running = False
                    return
                batch, self.waiting = self.waiting, []
            keys = sorted(TAGS, key=lambda key: key != self.loaded)
            self.classify(batch, keys)
            with self.lock:
                self.pending -= len(batch)

    def classify(self, batch, keys):
        for key in keys:
            if not self.models[key]:
                continue
            if key in TAGS:
                self.loaded = key
            for post in batch:
                start = time.monotonic()
                try:
                    if key in TAGS and self.failed:
                        prediction = {"error": True}
                    else:
                        prediction = self.live.predict(key, post["text"])
                    prediction["seconds"] = round(time.monotonic() - start, 2)
                except Exception as exc:  # noqa: BLE001 - keep serving if a model fails
                    print(f"{key} failed: {exc}", flush=True)
                    prediction = {"error": True}
                with self.lock:
                    post["predictions"][key] = prediction

    def state(self, presenter=False):
        with self.lock:
            return json.dumps(
                {
                    "posts": self.posts,
                    "presenter": presenter,
                    "selected": self.selected,
                    "available": self.available,
                    "loading": self.loading,
                    "failed": self.failed,
                    "pending": self.pending,
                    "models": self.models,
                    "paused": self.paused,
                    "results": self.results,
                },
                ensure_ascii=False,
            ).encode()


class Handler(BaseHTTPRequestHandler):
    def respond(self, content, mime="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/state":
            return self.respond(
                self.server.forum.state(self.client_address[0] == "127.0.0.1")
            )
        files = {
            "/": ("index.html", "text/html"),
            "/app.js": ("app.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
            "/city.svg": ("city.svg", "image/svg+xml"),
        }
        if self.path not in files:
            return self.send_error(404)
        name, mime = files[self.path]
        self.respond((HERE / name).read_bytes(), mime)

    def do_POST(self):
        if (
            self.path not in ("/posts", "/switch", "/explain")
            or self.headers.get("X-Demo") != "1"
        ):
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            if self.path in ("/switch", "/explain"):
                if self.client_address[0] != "127.0.0.1":
                    return self.send_error(403)
                if self.path == "/explain":
                    return self.explain(data["created"], data.get("size", 1))
                if data["key"] not in TAGS:
                    return self.send_error(400)
                if not self.server.forum.switch(data["key"]):
                    return self.send_error(409)
                return self.respond(b"{}")
            name, text = data["name"].strip(), data["text"].strip()
            if not 0 < len(text) <= 500 or len(name) > 32:
                raise ValueError
            (name + text).encode()
        except (ValueError, KeyError, AttributeError, TypeError):
            return self.send_error(400)
        if not self.server.forum.add(name or "Guest", text):
            return self.send_error(429)
        self.respond(b"{}")

    def explain(self, created, size):
        if type(size) is not int or size not in (1, 2):
            return self.send_error(400)
        forum = self.server.forum
        with forum.lock:
            post = next((p for p in forum.posts if p["created"] == created), None)
            if not post or "score" not in post["predictions"].get("berturk", {}):
                return self.send_error(404)
        if not forum.explaining.acquire(blocking=False):
            return self.send_error(409)
        try:
            result = forum.live.explain(post["text"], size)
        except (RuntimeError, ValueError):
            return self.send_error(503)
        finally:
            forum.explaining.release()
        self.respond(json.dumps(result, allow_nan=False).encode())

    def log_request(self, code, size=None):
        if code != 200:
            super().log_request(code, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--lan", action="store_true", help="Allow others on the network to post"
    )
    parser.add_argument(
        "--llm", choices=["auto", "both", *TAGS, "none"], default="auto"
    )
    args = parser.parse_args()
    train, _ = make_splits(load(ROOT / "offenseval2020-turkish.zip")["train"])
    sample = subset(train, 750, 1)
    with ThreadingHTTPServer(
        ("0.0.0.0" if args.lan else "127.0.0.1", args.port), Handler
    ) as server:
        forum = Forum(Live(sample, tfidf_lr(sample.text, sample.label)), args.llm)
        server.forum = forum
        for name, text in EXAMPLES:
            forum.add(name, text, True)
        print(f"Open http://127.0.0.1:{server.server_port}", forum.models, flush=True)
        if args.lan:
            try:
                # Consult the OS route without transmitting a packet.
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                    probe.connect(("192.0.2.1", 9))
                    host = probe.getsockname()[0]
                print(
                    f"Audience URL on this network: http://{host}:{server.server_port}",
                    flush=True,
                )
            except OSError:
                print(
                    "Use the host's LAN address to join from another device.",
                    flush=True,
                )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
