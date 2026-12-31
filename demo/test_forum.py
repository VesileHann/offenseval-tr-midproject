"""Smoke tests without model downloads or GPU access."""

import json
import unittest

from app import Forum


class FakeLive:
    def activate(self, key):
        pass

    def status(self):
        return dict.fromkeys(("baseline", "berturk", "gemma", "qwen"), True)

    def predict(self, key, text):
        if key == "gemma":
            raise TimeoutError
        return {"label": "OFF" if "salak" in text else "NOT"}


class ForumTests(unittest.TestCase):
    def test_predictions_are_attached_to_the_right_post(self):
        forum = Forum(FakeLive(), "both")
        forum.add("B", "salak")
        forum.add("A", "İstanbul")
        forum.fast.shutdown()
        forum.slow.shutdown()
        state = json.loads(forum.state())
        for post, label in zip(state["posts"], ["NOT", "OFF"], strict=True):
            for key in ("baseline", "berturk", "qwen"):
                self.assertEqual(post["predictions"][key]["label"], label)
            self.assertTrue(post["predictions"]["gemma"]["error"])
        self.assertEqual(forum.pending, 0)

    def test_single_llm_mode(self):
        forum = Forum(FakeLive(), "qwen")
        forum.add("A", "Merhaba")
        forum.fast.shutdown()
        forum.slow.shutdown()
        self.assertFalse(forum.models["gemma"])
        self.assertEqual(
            set(forum.posts[0]["predictions"]), {"baseline", "berturk", "qwen"}
        )

    def test_switch_preserves_history_and_queues_new_comments(self):
        from threading import Event

        started, release = Event(), Event()

        class ControlledLive(FakeLive):
            def activate(self, key):
                if key == "gemma":
                    started.set()
                    release.wait(5)

            def predict(self, key, text):
                return {"label": "OFF" if key == "gemma" else "NOT"}

        forum = Forum(ControlledLive(), "auto")
        forum.add("B", "one")
        forum.add("A", "two")
        forum.slow.submit(lambda: None).result()
        self.assertTrue(forum.switch("gemma"))
        self.assertTrue(started.wait(2))
        self.assertFalse(forum.switch("qwen"))
        forum.add("C", "third")
        forum.fast.shutdown()
        self.assertEqual(set(forum.posts[0]["predictions"]), {"baseline", "berturk"})
        release.set()
        forum.slow.shutdown()
        self.assertFalse(forum.loading)
        self.assertNotIn("gemma", forum.posts[2]["targets"])
        self.assertEqual(forum.posts[1]["predictions"]["gemma"]["label"], "OFF")
        self.assertEqual(forum.posts[1]["predictions"]["qwen"]["label"], "NOT")
        self.assertEqual(
            set(forum.posts[0]["predictions"]), {"baseline", "berturk", "gemma"}
        )

    def test_activation_failure_keeps_cpu_models_and_allows_retry(self):
        class OfflineLive(FakeLive):
            def activate(self, key):
                raise TimeoutError

        forum = Forum(OfflineLive(), "qwen")
        forum.add("A", "Merhaba")
        forum.slow.submit(lambda: None).result()
        self.assertTrue(forum.failed)
        self.assertTrue(forum.posts[0]["predictions"]["qwen"]["error"])
        forum.live = FakeLive()
        self.assertTrue(forum.switch("qwen"))
        forum.fast.shutdown()
        forum.slow.shutdown()
        self.assertFalse(forum.failed)
        self.assertEqual(forum.posts[0]["predictions"]["qwen"]["label"], "NOT")


class WordPairTests(unittest.TestCase):
    def test_overlapping_pairs_and_single_word_fallback(self):
        from unittest.mock import Mock

        from live import Live

        live = Live.__new__(Live)
        live.tokenizer = Mock()
        live.tokenizer.encode.return_value = [1, 2, 3]
        live.scores = Mock(return_value=[0.1, 0.9])
        result = live.explain("Sen aptal değilsin.", 2)
        self.assertEqual(
            [row[1] for row in result["parts"]], ["Sen aptal", "aptal değilsin"]
        )
        live.scores.assert_called_once_with(["değilsin.", "Sen ."])
        self.assertIn("message", live.explain("Merhaba", 2))
