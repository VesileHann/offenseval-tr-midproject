PY ?= uv run python

.PHONY: install baseline audit llm llm-v2 llm-v3 llm-26b finetune finetune-cv collect test-eval test test-all reproduce reproduce-gpu verify clean

install:
	uv venv
	uv pip install -e ".[dev]"

baseline:
	$(PY) scripts/run_baseline.py --curve
	$(PY) scripts/run_test_baseline.py

audit:
	$(PY) scripts/extract_errors.py
	$(PY) scripts/collect_results.py

llm: llm-v2

# Ablation C (v3 multi-token scoring); zero-shot is archived under v1 only.
llm-v3:
	$(PY) scripts/run_llm.py --model qwen3-8b   --mode fewshot  --runs 3 --batch 8 --scoring v3
	$(PY) scripts/run_llm.py --model gemma-2-9b --mode fewshot  --runs 3 --batch 8 --scoring v3
	$(PY) scripts/run_llm.py --model qwen3-14b  --mode fewshot  --runs 3 --batch 6 --scoring v3
	$(PY) scripts/run_llm.py --model gemma-4-12b --mode fewshot --runs 3 --batch 6 --scoring v3
	for model in qwen3-8b gemma-2-9b qwen3-14b gemma-4-12b; do \
		$(PY) scripts/run_llm_test.py --model $$model --mode fewshot --runs 1 2 3 --batch 4 --scoring v3; \
	done
	$(PY) scripts/evaluate_test.py --scoring v3 --out results/test_summary_v3.json
	$(PY) scripts/collect_results.py

llm-26b:
	$(PY) scripts/run_llm.py --model gemma-4-26b-a4b --mode fewshot --runs 3 --batch 16 --scoring v2
	$(PY) scripts/run_llm_test.py --model gemma-4-26b-a4b --mode fewshot --runs 1 2 3 --batch 16 --scoring v2
	$(PY) scripts/run_llm.py --model gemma-4-26b-a4b --mode fewshot --runs 3 --batch 16 --scoring v3
	$(PY) scripts/run_llm_test.py --model gemma-4-26b-a4b --mode fewshot --runs 1 2 3 --batch 16 --scoring v3
	$(PY) scripts/evaluate_test.py
	$(PY) scripts/evaluate_test.py --scoring v3 --out results/test_summary_v3.json
	$(PY) scripts/collect_results.py

llm-v2:
	for model in qwen3-8b gemma-2-9b qwen3-14b gemma-4-12b; do \
		$(PY) scripts/diagnose_option_tokens.py --model $$model --n 20; \
	done
	$(PY) scripts/run_llm.py --model qwen3-8b   --mode fewshot  --runs 3 --batch 8 --scoring v2
	$(PY) scripts/run_llm.py --model qwen3-8b   --mode zeroshot --runs 1 --batch 8 --scoring v1
	$(PY) scripts/run_llm.py --model gemma-2-9b --mode fewshot  --runs 3 --batch 8 --scoring v2
	$(PY) scripts/run_llm.py --model gemma-2-9b --mode zeroshot --runs 1 --batch 8 --scoring v1
	$(PY) scripts/run_llm.py --model qwen3-14b  --mode fewshot  --runs 3 --batch 6 --scoring v2
	$(PY) scripts/run_llm.py --model qwen3-14b  --mode zeroshot --runs 1 --batch 8 --scoring v1
	$(PY) scripts/run_llm.py --model gemma-4-12b --mode fewshot --runs 3 --batch 6 --scoring v2
	$(PY) scripts/run_llm.py --model gemma-4-12b --mode zeroshot --runs 1 --batch 8 --scoring v1
	for model in qwen3-8b gemma-2-9b qwen3-14b gemma-4-12b; do \
		$(PY) scripts/run_llm_test.py --model $$model --mode fewshot --runs 1 2 3 --batch 4 --scoring v2; \
	done
	$(PY) scripts/evaluate_test.py
	$(PY) scripts/collect_results.py

finetune:
	$(PY) scripts/run_finetune.py --model berturk --sizes 250 2000 6000 30000 --threshold fixed
	$(PY) scripts/run_finetune.py --model berturk --sizes 750 --threshold cv
	$(PY) scripts/run_finetune.py --model xlmr-base --sizes 750 --threshold fixed
	$(PY) scripts/collect_results.py

finetune-cv:
	$(PY) scripts/run_finetune.py --model berturk --sizes 750 --threshold cv --force
	$(PY) scripts/collect_results.py

collect:
	$(PY) scripts/collect_results.py

test-eval:
	$(PY) scripts/evaluate_test.py

test:
	uv run --extra dev python -m pytest -q

# CPU checks: unit tests plus byte-for-byte reproduction of the frozen summaries
# (needs the official ZIP in the repository root).
test-all: test verify

verify:
	bash scripts/reproduce.sh verify

# Remove caches only; never touches results/ or the data ZIP.
clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache

reproduce:
	bash scripts/reproduce.sh

reproduce-gpu:
	bash scripts/reproduce.sh gpu
