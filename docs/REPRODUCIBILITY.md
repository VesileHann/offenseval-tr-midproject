# Reproducibility

## Fixed seeds and versions

| Item | Value |
|---|---|
| Train/dev split | seed 42, stratified, 1,756 dev |
| Subset *k* | seed 42 + k, stratified |
| Bootstrap | seed 42, 10,000 resamples |
| Python | 3.13.16 on Colab; 3.14.8 local |
| scikit-learn | 1.9.1 |
| torch / transformers | 2.14.1 / 5.22.1 (archived runs); 2.15.0 / 5.22.2 (local CV runs) |
| Quantization | 4-bit NF4, double quantization; bf16 compute on Ampere+, fp16 on T4 (no native bf16) |

## One-command CPU reproduction

```bash
uv venv
uv pip install -e ".[dev]"
bash scripts/reproduce.sh          # CPU
# or: bash scripts/reproduce.sh gpu   # + LLM runs
```

The individual steps are:

```bash
uv run python scripts/run_baseline.py --curve
uv run python scripts/run_test_baseline.py
uv run python scripts/extract_errors.py
uv run python scripts/collect_results.py
uv run pytest -q
```

This downloads the official zip (SHA-256 checked), rebuilds the split and
subsets, the dev/test TF-IDF curves and the 60-error audit.

## LLM reproduction

```bash
export HF_TOKEN=...
uv pip install -e ".[llm]"
uv run python scripts/diagnose_option_tokens.py --model gemma-2-9b --n 20
# Archived paper scorer:
uv run python scripts/run_llm.py --model gemma-4-12b --mode fewshot --runs 3 --batch 6 --scoring v2
uv run python scripts/run_llm.py --model gemma-4-12b --mode zeroshot --runs 1 --batch 8 --scoring v2
# Optional multi-token scorer:
uv run python scripts/run_llm.py --model gemma-4-12b --mode fewshot --runs 3 --batch 6 --scoring v3
uv run python scripts/collect_results.py
uv run python scripts/evaluate_test.py --scoring v3 --out results/test_summary_v3.json
```

Each run writes one JSON and its score CSVs under `results/llm/<model>/`. A lost
Colab session therefore costs one run, not the experiment. The archived v3 runs
are under `results/llm/<model>/fewshot_v3_run*`, and the v3 test summary is
`results/test_summary_v3.json`.

### Colab session policy

Use project-prefixed session names (`offenseval-tr-v3`, `offenseval-tr-speed`;
do not reuse another project's name). `colab run` tears its VM down after the
script, but a session created with `colab new` must be stopped explicitly:

```bash
colab stop -s offenseval-tr-v3
colab sessions          # verify no project session remains
```

Download artifacts and remove `/content/.hf_token` before stopping. Idle
sessions consume compute units; never leave an instance allocated after the job
or overnight.

## Fine-tuning reproduction

```bash
uv pip install -e ".[finetune]"
uv run python scripts/run_finetune.py --model berturk --sizes 250 2000 6000 30000 --threshold fixed
uv run python scripts/run_finetune.py --model berturk --sizes 750 --threshold cv
uv run python scripts/run_finetune.py --model xlmr-base --sizes 750 --threshold fixed
uv run python scripts/collect_results.py
```

fp16 mixed precision on an NVIDIA L4 (Colab). Finished runs are skipped, so a
lost session costs one run. Retraining a saved run gives the same dev macro-F1
to three decimals. Add `--force` to recompute runs that already have a JSON;
`make finetune-cv` does this for the 750-label CV-threshold update.

## Expected numbers

`results/summary.json` must match `docs/RESULTS.md`. The baseline check is
`dev macro-F1 = 0.7634` at 30,000 labels and `test macro-F1 = 0.7626` with 95% CI
[0.7454, 0.7793].

## Known constraints

- Gemma-4-26B-A4B needs more than the 22 GB usable on an L4; it is included in
  the model registry for completeness but is not runnable on that device.
- All calibrated models use three runs.
- The test set was scored once for the deterministic baseline; archived method
  test runs were produced after the method freeze.
- The archived paper numbers use v2. A v3 run is a separate method version and
  must not be merged into the v2 summaries.
- BERTurk inference speed is measured on the same L4, fp16, batch 16 and
  max-length 128, over the 1,756 development tweets after 64 warm-up tweets;
  the three-pass mean is stored in `results/timing_berturk.json`.
