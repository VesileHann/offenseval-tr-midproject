import math

import numpy as np
import pytest

from offenseval_tr.llm import _mass_summary, make_prompt, option_ids, score_texts_multi


class FakeTokenizer:
    chat_template = "fake"
    bos_token = "<bos>"
    bos_token_id = 1

    def __init__(self, template_bos=True):
        self.template_bos = template_bos

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        assert tokenize is False and add_generation_prompt
        prefix = "<bos>" if self.template_bos else ""
        body = "".join(m["content"] for m in messages)
        return f"{prefix}<user>{body}<assistant>"

    def encode(self, text, add_special_tokens=False):
        ids = {"A": 10, " A": 10, "B": 12, " B": 13}
        return [ids[text]]


EXAMPLES = [{"text": "off", "label": "OFF"}, {"text": "not", "label": "NOT"}]


def test_v1_keeps_answer_in_user_turn():
    prompt = make_prompt(FakeTokenizer(), "tweet", EXAMPLES)
    assert prompt.endswith("Tweet: tweet\nCevap:<assistant>")
    assert prompt.count("<bos>") == 1


def test_v2_moves_answer_to_assistant_turn():
    prompt = make_prompt(FakeTokenizer(), "tweet", EXAMPLES, prefill=True)
    assert prompt.endswith("<assistant>Cevap:")
    assert "Tweet: tweet\nCevap:<assistant>" not in prompt
    assert prompt.count("<bos>") == 1


def test_v2_adds_bos_when_template_omits_it():
    prompt = make_prompt(FakeTokenizer(template_bos=False), "tweet", EXAMPLES, prefill=True)
    assert prompt.startswith("<bos><user>")
    assert prompt.count("<bos>") == 1


def test_v1_does_not_add_bos_itself():
    prompt = make_prompt(FakeTokenizer(template_bos=False), "tweet", EXAMPLES)
    assert not prompt.startswith("<bos>")


def test_english_instruction_keeps_the_rest_of_the_prompt():
    prompt = make_prompt(FakeTokenizer(), "tweet", EXAMPLES, prefill=True,
                         instruction_language="en")
    assert "Classify the following tweets as offensive (A) or not offensive (B)." in prompt
    assert "Aşağıdaki tweetleri" not in prompt
    assert "Tweet: tweet" in prompt
    assert prompt.endswith("<assistant>Cevap:")


def test_unknown_instruction_language_is_rejected():
    try:
        make_prompt(FakeTokenizer(), "tweet", EXAMPLES, instruction_language="de")
    except ValueError as exc:
        assert "instruction language" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_system_instruction_is_optional():
    plain = make_prompt(FakeTokenizer(), "tweet", EXAMPLES, prefill=True)
    with_system = make_prompt(FakeTokenizer(), "tweet", EXAMPLES, prefill=True, use_system=True)
    assert "Sen bir Türkçe tweet sınıflandırıcısısın" not in plain
    assert "Sen bir Türkçe tweet sınıflandırıcısısın" in with_system
    assert with_system.endswith("<assistant>Cevap:")


def test_option_ids_dedupes_space_variant():
    tok = FakeTokenizer()
    assert option_ids(tok) == {"A": [10], "B": [12]}
    assert option_ids(tok, variants=True) == {"A": [10], "B": [12, 13]}


def test_example_order_seed_is_deterministic_and_does_not_mutate_input():
    examples = [{"text": f"t{i}", "label": "OFF" if i % 2 else "NOT"} for i in range(8)]
    original = [dict(e) for e in examples]
    base = make_prompt(FakeTokenizer(), "tweet", examples)
    shuffled = make_prompt(FakeTokenizer(), "tweet", examples, order_seed=7)
    assert make_prompt(FakeTokenizer(), "tweet", examples, order_seed=7) == shuffled
    assert any(make_prompt(FakeTokenizer(), "tweet", examples, order_seed=s) != base for s in range(8))
    assert examples == original


def test_mass_summary_reports_median_and_low_mass_share():
    summary = _mass_summary([math.log(0.1), math.log(0.9)])
    assert math.isclose(summary["median_log"], math.log(0.3), rel_tol=1e-12)
    assert summary["share_below_0.5"] == 0.5


def test_multi_token_scoring_skips_markdown_prefix():
    torch = pytest.importorskip("torch")

    class Batch(dict):
        def to(self, device):
            return self

    class ScoringTokenizer:
        pad_token_id = 0

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True,
                     max_length=2048, add_special_tokens=False):
            assert return_tensors == "pt"
            ids = [[5, 6] for _ in texts]
            return Batch(input_ids=torch.tensor(ids), attention_mask=torch.ones_like(torch.tensor(ids)))

        def decode(self, ids, skip_special_tokens=True):
            return "**" if list(ids) == [12] else ""

    class ScoringModel:
        device = "cpu"

        def __call__(self, input_ids, attention_mask, output_hidden_states=False):
            batch, length = input_ids.shape
            logits = torch.full((batch, length, 13), -10.0)
            if length == 2:
                logits[:, -1, 12] = 10.0
            else:
                logits[:, -1, 10] = 3.0
                logits[:, -1, 11] = 1.0
            return type("Output", (), {"logits": logits})()

    for fp32 in (False, True):
        scores, timing = score_texts_multi(
            ScoringModel(), ScoringTokenizer(), ["prompt", "prompt2"],
            {"A": [10], "B": [11]}, batch=2, max_answer_tokens=3,
            answer_mass_threshold=0.5, fp32=fp32)

        assert timing["answer_positions"] == [1, 1]
        assert timing["initial_scores"] == [0.0, 0.0]
        assert timing["answer_prefixes"] == ["**", "**"]
        assert all(math.isclose(s, 2.0, abs_tol=1e-5) for s in scores)
        assert all(m < 0 for m in timing["log_mass"])
        assert timing["fp32_fallback"] == fp32
