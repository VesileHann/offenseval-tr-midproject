# Reproducibility

## Fixed seeds and versions

| Item | Value |
|---|---|
| Train/dev split | seed 42, stratified, 1,756 dev |
| Subset *k* | seed 42 + k, stratified |
| Bootstrap | seed 42, 10,000 resamples |
| Python | 3.13.16 on Colab; 3.14.8 local |
| scikit-learn | 1.9.1 |
| torch / transformers | 2.14.1 / 5.22.1 (archived runs); 2.15.0 / 5.22.2 (local CV runs); 2.14.1 / 5.24.1 (Gemma-4-26B-A4B runs) |
| Lock file | `uv.lock` holds one resolution per supported Python range: on Python 3.12+ `uv run` installs numpy 2.5.4, pandas 3.1.1 and scikit-learn 1.9.1; older Pythons get older pins. The GPU runs above used Colab's own torch/transformers, not the lock file. |
| CV run metadata | The archived BERTurk-750 JSONs keep `versions` from the original training run (2.14.1 / 5.22.1). The CV threshold was recomputed later with 2.15.0 / 5.22.2; new CV runs record this in `cv_versions`. |
| Quantization | 4-bit NF4, double quantization for `nn.Linear`; bf16 compute on Ampere+, fp16 on T4 (no native bf16). Gemma-4-26B-A4B MoE expert tensors additionally use per-expert 64-value NF4 blocks with fp32 absmax (no double quantization of those absmax values; byte-compatible with bitsandbytes NF4). |

## One-command CPU reproduction

```bash
uv venv
uv pip install -e ".[dev]"
bash scripts/reproduce.sh verify   # compare both archived summaries byte for byte
bash scripts/reproduce.sh cpu      # isolated CPU pipeline under runs/
.venv/bin/python scripts/paper_analysis.py
.venv/bin/python scripts/paper_tables.py
uv run --no-sync --with matplotlib python scripts/paper_figures.py
```

The verification mode validates IDs, predictions, finite scores, thresholds,
model identity, scoring version and complete run sets before comparing summaries.
The secondary analysis uses 10,000 bootstrap draws with seed 42 and 500 stratified
calibration draws per run and size with seed 42 + k. Table IV intervals resample
runs independently within each system and share tweet draws. Training subsets
overlap for runs 1–3. The shared-subset check is descriptive.

For new GPU runs install the GPU extras and set HF_TOKEN for the gated models.
The fresh mode (also called gpu) refuses to reuse an existing directory.
Resume skips completed stages and reuses completed encoder runs. Keep the same
checkout, GPU configuration and dependencies when resuming. A fresh run on a
single GPU will differ numerically from the historical mixed-hardware archive.

```bash
uv pip install -e ".[dev,llm,finetune]"
bash scripts/reproduce.sh fresh runs/experiment
bash scripts/reproduce.sh resume runs/experiment
```

These lower-level commands write to the current directory’s results tree.
Use an isolated checkout to preserve archived files.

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
uv run python scripts/run_llm.py --model gemma-4-12b --mode zeroshot --runs 1 --batch 8 --scoring v1
# Scoring ablation C (multi-token v3):
uv run python scripts/run_llm.py --model gemma-4-12b --mode fewshot --runs 3 --batch 6 --scoring v3
uv run python scripts/collect_results.py
uv run python scripts/evaluate_test.py --scoring v3 --out results/test_summary_v3.json
```

The exploratory 26B model uses the NF4 MoE-expert packing hook and batch 16:

```bash
uv run python scripts/run_llm.py --model gemma-4-26b-a4b --mode fewshot --runs 3 --batch 16 --scoring v2
uv run python scripts/run_llm_test.py --model gemma-4-26b-a4b --mode fewshot --runs 1 2 3 --batch 16 --scoring v2
uv run python scripts/run_llm.py --model gemma-4-26b-a4b --mode fewshot --runs 3 --batch 16 --scoring v3
uv run python scripts/run_llm_test.py --model gemma-4-26b-a4b --mode fewshot --runs 1 2 3 --batch 16 --scoring v3
# Archived v1 zero-shot dev pass and generation-based contamination check:
uv run python scripts/run_llm.py --model gemma-4-26b-a4b --mode zeroshot --runs 1 --batch 16 --scoring v1
uv run python scripts/contamination_check.py --models gemma-4-26b-a4b --limit 100 --batch 8
```

Each run writes one JSON and its score CSVs under `results/llm/<model>/`. A lost
Colab session therefore costs one run, not the experiment. The v3 scoring
ablation (Ablation C) runs are under `results/llm/<model>/fewshot_v3_run*`, and
the v3 test summary is `results/test_summary_v3.json`.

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

- Gemma-4-26B-A4B's stock bitsandbytes load needs roughly 48 GB of GPU memory
  because its 3-D MoE expert parameters are not quantized by bitsandbytes. Our
  `moe_quant.py` loader hook packs those experts in NF4 blocks, which lets the
  26B model fit on an L4 (about 20 GB peak VRAM at batch 16, about 140 s to
  load). It is an additional exploratory model, not one of the four primary
  comparison models; its runs are archived under `results/llm/gemma-4-26b-a4b/`.
- All calibrated models use three runs.
- The test set was scored once for the deterministic baseline; archived method
  test runs were produced after the method freeze.
- The primary paper numbers use v2. A v3 run is the scoring ablation (Ablation C)
  and must not be merged into the v2 summaries.
- BERTurk inference speed is measured on an L4, fp16, batch 16 and
  max-length 128, over the 1,756 development tweets after 64 warm-up tweets;
  the three-pass mean is stored in `results/timing_berturk.json`.

## Matched development comparison

The revised experiment used the [recorded runtime](../results/matched/environment.json)
and model revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`. To recompute
the contrasts from the checked-in scores run
`.venv/bin/python scripts/matched_analysis.py`. To repeat inference, use
one runtime, GPU, model revision, package environment and batch size.
Run from the repository root with GPU dependencies installed. Keep these
artifacts separate from the original v2 and v3 score files.

```bash
for lang in tr en; do
  .venv/bin/python scripts/run_llm.py --model gemma-2-9b --mode fewshot \
    --scoring v3 --batch 8 --runs 3 --out runs/matched --instruction-language "$lang"
done
.venv/bin/python scripts/matched_analysis.py --folder runs/matched
```

The first-position and search scores come from the same forward pass.
For each run and condition the threshold is refit on the same 742 labels.
The language contrast compares English and Turkish first-position scores.
The search contrast compares the two score columns within a language.
All intervals here use paired tweet resampling conditional on the three runs.
This exploratory analysis uses development labels only for evaluation.
