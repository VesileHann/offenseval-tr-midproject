import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "collect_results.py"
    spec = importlib.util.spec_from_file_location("collect_results", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_llm_groups_do_not_mix_scoring_or_shuffle():
    key = _module()._llm_group_key
    base = {"model": "gemma-2-9b", "mode": "fewshot"}
    assert key(base) == "gemma-2-9b_fewshot"
    assert key({**base, "scoring": "v1"}) == "gemma-2-9b_fewshot"
    assert key({**base, "scoring": "v2"}) == "gemma-2-9b_fewshot_v2"
    assert key({**base, "scoring": "v2", "shuffled_examples": True}) == "gemma-2-9b_fewshot_v2_shuf"
    assert key({**base, "shuffled_examples": True}) == "gemma-2-9b_fewshot_shuf"


def test_v3_runs_are_kept_out_of_summary():
    include = _module()._summary_run
    assert include({"scoring": "v1"})
    assert include({"scoring": "v2"})
    assert not include({"scoring": "v3"})
