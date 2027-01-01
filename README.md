# OffensEval-TR: fine-tuning vs threshold-calibrated open LLMs with 750 labels

Team 10 · CSE 484 / CSE 654 Natural Language Processing · Fall 2026

This repository contains the code, fixed data splits, frozen-test predictions,
error audit, reproduction scripts and final report for our project on Turkish
offensive language identification.

We compare BERTurk and open LLMs with 750 labels per run. The first three
training subsets are shared. BERTurk uses seven more subsets in its ten-run mean.
Each LLM uses eight examples and 742 calibration tweets.

[Final report, IEEE Access format (PDF)](paper/ieee-access/Team10_IEEE_Access.pdf) · [LaTeX source](paper/ieee-access/) · [Revised article](paper/Team10_Research_Article_Draft_final_typst.pdf) · [Methods](docs/METHOD.md) · [Reproduction](docs/REPRODUCIBILITY.md)

[Final presentation (PDF)](presentation/output/Team10_Final.pdf) · [PowerPoint](presentation/output/OffensEval-TR.pptx)

## Presentation demo

[Run the live forum](demo/README.md) to classify Turkish comments with TF-IDF,
BERTurk and local Ollama models. The demo keeps live predictions separate from
the frozen test results.

## Frozen-test method results

| System | Test macro-F1 | Runs |
|---|---:|---:|
| TF-IDF + logistic regression, 750 labels | 0.620 ± 0.012 | 10 |
| BERTurk-750, 5-fold CV threshold | 0.761 ± 0.012 | 10 |
| Gemma-2-9B, v2 few-shot | 0.771 ± 0.007 | 3 |
| Qwen3-8B, v2 + system prompt | 0.718 ± 0.006 | 3 |
| Qwen3-14B, v2 + system prompt | 0.764 ± 0.007 | 3 |
| Gemma-4-12B, v2 | 0.793 ± 0.017 | 3 |
| Gemma-4-26B-A4B, v2 (NF4 expert packing) | 0.819 ± 0.009 | 3 |

The post-hoc comparison with TF-IDF on the same ten subsets gave BERTurk a
+0.141 advantage (paired 95% interval +0.128 to +0.155).

The pre-specified 0.02-gap rule **fails against Gemma-2-9B** (BERTurk − Gemma =
−0.009; one-sided 95% lower bound −0.022) and **passes against Qwen3-8B**
(BERTurk − Qwen = +0.044; lower +0.031). The formal answer is therefore **no**:
BERTurk beat Qwen3-8B. The comparison with Gemma-2-9B was inconclusive.
In the exploratory comparisons, Qwen3-14B scored 0.764, Gemma-4-12B scored
0.793 and Gemma-4-26B-A4B scored 0.819. Only the two Gemma-4 models had
95% intervals for the test gap that excluded zero.

On the three shared subsets BERTurk averages 0.7637. With all runs,
resampling both runs and tweets gives 95% intervals of [+0.025, +0.062]
against Qwen3-8B and [−0.028, +0.010] against Gemma-2-9B. The latter
comparison leaves the direction uncertain. The pre-specified rule is unchanged.

### Matched development follow-up

The matched Gemma-2-9B follow-up used one L4, BF16 and batch 8 for all six
development runs. With first-position scoring, English averaged 0.7775 and
Turkish 0.7764. The paired gap was +0.0011 (95% interval −0.0074 to +0.0097).
Within the same forward passes, prefix search changed one Turkish prediction
and four English predictions out of 5,268 per language after recalibration.
The original frozen comparison is unchanged.
See [matched results](results/matched/summary.json) and [reproduction instructions](docs/REPRODUCIBILITY.md#matched-development-comparison).

### Archived secondary comparisons

The original language and scoring comparisons also varied GPU and precision.
Treat the archived differences as comparisons of configurations.
Ablation B keeps the Turkish examples, order and answer cue but translates the
task instruction into English: Gemma-2-9B scores **0.7771 ± 0.0081** on dev,
against **0.7773 ± 0.0050** for Turkish (difference −0.0002, 95% interval
[−0.0089, +0.0083]; interval includes zero). On the first 100 test tweets, a
zero-shot generation check found an A/B label for 100/100 after optional Markdown
emphasis and no verbatim test tweet; agreement was 65/100 (Gemma-2-9B), 74/100
(Qwen3-8B), 77/100 (Qwen3-14B), 85/100 (Gemma-4-12B) and 85/100 (the exploratory
Gemma-4-26B-A4B). See Sections VI-H–VI-J of
the paper and `results/contamination/summary.json`.

Ablation C (v3) replaces the single answer-position score with a short greedy
multi-token prefix search and recalibrates the threshold. It stays close to v2
and gives the same formal test decisions: dev 0.776/0.725/0.778/0.774 and test
0.770/0.719/0.764/0.796 for Gemma-2-9B, Qwen3-8B, Qwen3-14B and Gemma-4-12B.
For the exploratory Gemma-4-26B-A4B, every answer is at position 0, so v3 is
identical to v2 (dev 0.825 ± 0.008, test 0.819 ± 0.009). See
`results/test_summary_v3.json` and `docs/RESULTS.md`.

## Development results (dev, 1,756 tweets)

Final v2 dev means are
Gemma-2-9B **0.777 ± 0.005**, Qwen3-8B **0.724 ± 0.007**, Qwen3-14B
**0.778 ± 0.006**, Gemma-4-12B **0.777 ± 0.012**, Gemma-4-26B-A4B
**0.825 ± 0.008** (exploratory), and BERTurk-750 **0.767 ± 0.015**; the test
table above is authoritative.

<details>
<summary>Archived v1 LLM scoring (superseded by v2; kept for the record)</summary>

| System | Zero-shot | Calibrated | Calibration Δ | Runs |
|---|---:|---:|---:|---:|
| TF-IDF + LR, 750 labels | — | 0.613 ± 0.015 | — | 10 |
| Qwen3-8B | 0.162 | 0.628 ± 0.034 | +0.466 | 3 |
| Gemma-2-9B | 0.412 | 0.500 ± 0.048 | +0.088 | 3 |
| Qwen3-14B | 0.171 | **0.773 ± 0.009** | +0.602 | 3 |
| Gemma-4-12B | 0.763 | 0.790 ± 0.007 | +0.027 | 3 |

</details>

**Fine-tuning arm (dev):**

| System | 250 | 750 | 2,000 | 6,000 | 30,000 |
|---|---:|---:|---:|---:|---:|
| BERTurk | 0.680 ± 0.052 | **0.767 ± 0.015** | 0.793 ± 0.006 | 0.806 ± 0.004 | 0.832 ± 0.003 |
| XLM-R-base (Ablation A) | — | 0.670 ± 0.025 | — | — | — |
| TF-IDF + LR | 0.557 ± 0.020 | 0.613 ± 0.015 | 0.673 ± 0.009 | 0.727 ± 0.005 | 0.763 |

10 runs at 250/750/2,000 labels, 3 at 6,000/30,000. At 750 labels BERTurk is
above Qwen3-8B but below Gemma-2-9B (the two LLMs named in the proposal),
Qwen3-14B and Gemma-4-12B on dev. Ablation A: BERTurk − XLM-R = +0.097 (paired
bootstrap over dev tweets, 95% CI [+0.080, +0.116]; both thresholded at 0.5).

The frozen test baseline scores TF-IDF with 30,000 labels at **0.763** macro-F1
(95% bootstrap CI [0.745, 0.779]); with 750 labels it reaches 0.620 ± 0.012.
The deterministic baseline was scored once on test; all method results are now
frozen and reported above.

## Method

- **Data:** official OffensEval-TR 2020 release (Çöltekin, LREC 2020), annotations
  CC BY 2.0. 31,756 official training tweets split into 30,000 train / 1,756 dev
  (stratified, seed 42); 3,528 official test tweets.
- **Fine-tuning arm:** BERTurk with a classification head; 128 tokens, batch 16,
  lr 2e-5 with 10% warm-up, class-weighted loss, 4 epochs or 400 updates
  (whichever is longer), no early stopping. Run *k* uses subset *k* and seed 42 + k.
  The 750-label threshold is chosen by 5-fold out-of-fold predictions inside
  those 750 tweets; the learning-curve sizes keep P(OFF) > 0.5.
- **LLM arm:** 4-bit NF4 open decoders. Turkish instructions, 8 labelled examples
  (4 offensive, 4 not), answer options A/B. The model does not write a free
  answer: the archived v2 runs read `log P(A) − log P(B)` at the first answer
  position. The v3 scoring ablation can additionally follow up to eight prefix
  tokens until the A/B mass reaches 0.5 or the top token is A/B, so a leading
  Markdown or answer-cue token does not hide the answer. The threshold maximises macro-F1
  on the other 742 labelled tweets and is applied once to dev. See
  `docs/METHOD.md`.
- **Protocol:** macro-F1; 10 BERTurk runs at 250/750/2,000 labels and 3 at
  6,000/30,000; 3 few-shot runs per model and 1 zero-shot run; paired bootstrap with
  10,000 resamples; BERTurk counts as better only if its mean gap is at least
  0.02 and the one-sided 95% lower bound of the bootstrap gap is above 0.

## Measured development throughput

| System | GPU | Batch | Tweets/s |
|---|---|---:|---:|
| BERTurk, FP16 inference | L4 | 16 | 1,484 |
| Qwen3-8B | T4 | 4 | 1.14–1.37 |
| Gemma-2-9B | T4 | 4 | 1.46–1.72 |
| Qwen3-14B | T4 | 2 | 0.66–0.79 |
| Gemma-4-12B | T4 | 2 | 1.00–1.15 |
| Gemma-4-26B-A4B | L4 | 16 | 3.58–4.05 |

Ranges cover the three v2 few-shot runs. The 12 T4 calibration and development
passes took 7.70 GPU-hours combined, excluding model loading and test inference.
See [the computed statistics](results/paper_analysis.json).

Gemma-4-26B-A4B needs roughly 48 GB of GPU
memory with the stock bitsandbytes loader because its custom MoE expert
parameters are not quantized by bitsandbytes. The `moe_quant.py` hook packs
those experts in NF4 blocks, so the 26B model now loads on an L4 (about 20 GB
peak VRAM at batch 16, about 140 s to load); it is archived as an additional
exploratory model.

## Repository layout

```
src/offenseval_tr/        importable package
  data.py                 official zip loader, fixed split, subsets
  metrics.py              macro-F1, bootstrap CI, paired bootstrap, threshold
  baselines.py            majority and TF-IDF + logistic regression
  llm.py                  prompt construction, 4-bit scoring, calibration
  moe_quant.py            NF4 packing of Gemma-4-26B-A4B MoE expert weights for L4
  finetune.py             BERTurk / XLM-R fine-tuning on the shared subsets
scripts/                  thin command-line entry points
  run_baseline.py         dev curve and saved split/subsets
  run_test_baseline.py    frozen-test baseline with CI
  extract_errors.py       275 dev errors + reproducible 60-error audit
  run_llm.py              zero-shot / few-shot calibration
  run_llm_test.py         frozen-test scoring with saved dev prompts/thresholds
  run_finetune.py         fine-tuning runs (learning curve, Ablation A)
  evaluate_test.py        frozen-test macro-F1 and paired bootstrap
  zero_shot_diagnostics.py zero-shot thresholds and score distributions
  contamination_check.py  first-100 test-tweet generation check
  collect_results.py      aggregate results/summary.json
results/
  baseline/               curves, ids, subsets, test predictions
  llm/<model>/            run JSON + calibration/dev/test score CSVs; v3 where saved
  finetune/<model>/       one JSON + dev/test score CSV per run
  errors/                 dev errors and audit
  diagnostics/             option-token diagnostics for the v1/v2 scoring check
  contamination/           first-100 test-tweet generation check
  figures/                 deck figures
  summary.json            every v2 number used in the report
  test_summary.json       frozen-test v2 summary and paired comparisons
  test_summary_v3.json    Ablation C (v3) test summary
  zero_shot_diagnostics.json why calibration helps some models more
  timing_tfidf.json       CPU fit and predict times
  timing_from_logs.json   GPU pass times parsed from run logs
  timing_berturk.json     BERTurk inference speed on the dev set
docs/                     method, results, error analysis, result schema,
                          reproducibility, Project Card, team, accessibility
paper/                    final IEEE Access report (LaTeX/PDF), revised article
                          (Typst/PDF), figures and archived drafts
tests/                    CPU-only unit tests
```

## Reproduce the main results table (one command)

```bash
uv venv --python 3.13
uv pip install -e ".[dev]"
uv run python scripts/main_table.py
```

`main_table.py` re-scores the archived frozen-test predictions of the encoder
and LLM systems (it downloads the official OffensEval-TR zip and checks its
SHA-256), checks the recomputed summary against `results/test_summary.json`
(floats within 1e-9), recomputes the 750-label TF-IDF baseline on the same ten
subsets, and prints the paper's main table: test macro-F1 mean ± SD, the gap to
BERTurk-750 and the one-sided 95% paired-bootstrap lower bound. It needs no GPU
and trains no neural model. Retraining the neural systems from scratch needs a
GPU; see the LLM and fine-tuning sections below.

### Library versions

| Package | Version |
|---|---|
| Python | 3.13.16 (Colab GPU runs), 3.14.8 (local CPU runs), 3.13.18 (matched language runs) |
| numpy / pandas / scikit-learn | 2.5.4 / 3.1.1 / 1.9.1 (`uv.lock`, Python ≥ 3.12; archived CPU metadata used pandas 3.0.6) |
| torch / transformers | 2.14.1 / 5.22.1 (archived GPU runs); 2.15.0 / 5.22.2 (BERTurk CV thresholds); 2.14.1 / 5.24.1 (Gemma-4-26B-A4B) |
| bitsandbytes / accelerate | 0.51.0 / 1.16.0 (matched runs) |
| Quantisation | 4-bit NF4 with double quantisation; FP16 compute on T4, BF16 on L4/A100 |

`uv.lock` pins the CPU stack. Full details are in `docs/REPRODUCIBILITY.md`.

### Seeds

| What | Seed |
|---|---|
| Train / dev split (stratified, 1,756 dev tweets) | 42 |
| Label subset *k* and run *k* (BERTurk; XLM-R at 750) | 42 + k (10 runs at 250, 750 and 2,000 labels; 3 runs at 6,000 and at 30,000; 30,000 uses the full training pool) |
| LLM prompt examples, run *k* | 42 + 100k for the offensive examples, 43 + 100k for the non-offensive ones |
| BERTurk 5-fold CV threshold, run *k* | fold split seed 42 + k |
| Paired bootstrap (10,000 resamples), error-sample draw | 42 |
| Calibration-size draws (per run *k* and size) | 42 + k |

## Quickstart

```bash
uv venv
uv pip install -e ".[dev]"

# Check archived test results and rebuild CPU baselines in a new directory
bash scripts/reproduce.sh verify
bash scripts/reproduce.sh cpu

# Individual commands below write directly to results/
uv run python scripts/run_baseline.py --curve
uv run python scripts/run_test_baseline.py
uv run python scripts/extract_errors.py
uv run python scripts/collect_results.py
uv run pytest -q
```

The official zip is downloaded automatically and checked against SHA-256
`7977e962…c9c2f2`. The zip is not committed.

### LLM arm (GPU, 4-bit)

```bash
export HF_TOKEN=...
uv pip install -e ".[llm]"
# The archived paper runs use v2. v3 adds multi-token answer search.
uv run python scripts/diagnose_option_tokens.py --model gemma-2-9b --n 20
uv run python scripts/run_llm.py --model gemma-2-9b --mode fewshot --runs 3 --batch 4 --scoring v2 --instruction-language en
uv run python scripts/contamination_check.py --models gemma-2-9b qwen3-8b qwen3-14b gemma-4-12b --limit 100 --batch 4
uv run python scripts/run_llm.py --model gemma-4-12b --mode fewshot --runs 3 --batch 6 --scoring v2
uv run python scripts/run_llm.py --model gemma-4-12b --mode zeroshot --runs 1 --batch 8 --scoring v1
uv run python scripts/run_llm_test.py --model gemma-4-12b --mode fewshot --runs 1 2 3 --batch 4 --scoring v2
uv run python scripts/run_llm.py --model gemma-4-26b-a4b --mode fewshot --runs 3 --batch 16 --scoring v2
uv run python scripts/run_llm_test.py --model gemma-4-26b-a4b --mode fewshot --runs 1 2 3 --batch 16 --scoring v2
uv run python scripts/evaluate_test.py
uv run python scripts/collect_results.py
```

Models: `qwen3-8b`, `gemma-2-9b`, `qwen3-14b`, `gemma-4-12b`,
`gemma-4-26b-a4b` (uses the NF4 MoE-expert hook and fits an L4 at batch 16). A run writes one JSON plus its
dev and calibration score CSVs, so a lost session costs one run, not the
experiment.

### Fine-tuning arm (GPU)

```bash
uv pip install -e ".[finetune]"
uv run python scripts/run_finetune.py --model berturk --sizes 250 2000 6000 30000 --threshold fixed
uv run python scripts/run_finetune.py --model berturk --sizes 750 --threshold cv
uv run python scripts/run_finetune.py --model xlmr-base --sizes 750 --threshold fixed
uv run python scripts/collect_results.py
```

One run at 750 labels takes about 35 s of training on an L4; one at 30,000
took 1,657 to 1,724 s (about 29 minutes) because the three runs shared one
L4. Alone, a run takes about 11 minutes (7,500 updates at the 0.087 s/update
measured at 750 labels). Test predictions are saved in `*_test_scores.csv`
and scored by `scripts/evaluate_test.py` (see `results/test_summary.json`).

## Contributing

See `CONTRIBUTING.md` for branch/PR rules, the result schema and the CI
commands. Teammates work on branches and open pull requests; `main` is kept
reproducible.

## Data and licence

- **Data:** [OffensEval-TR 2020](https://coltekin.github.io/offensive-turkish/),
  Çöltekin, LREC 2020. Annotations are CC BY 2.0; the tweets remain subject
  to Twitter/X terms. The data is not redistributed here.
- **Code:** MIT (see `LICENSE`).
- **Model licences:** Qwen3 (Apache 2.0), Gemma 2 (Gemma Terms of Use; access is gated
  on Hugging Face), Gemma 4 (Apache 2.0).

## Team

Team 10: Vesile Han, Gürkan Göztepeli, Mert Uğur, Utku Gökçek. The contribution
split is recorded in `docs/TEAM.md`.

We used Claude Opus 5.5, DeepSeek V4.1 Flash through the OpenCode harness,
and GPT 6.3 Astra in OpenAI Codex. The [AI disclosure](docs/TEAM.md#ai-disclosure)
describes how we used each tool and SeaSlides.
Every number in `results/summary.json` is generated by the scripts in this
repository and was checked by the team.

## Citation

```bibtex
@misc{team10_offensevaltr_2026,
  title  = {Same Labels, Different Uses: Fine-Tuning and Calibrated Prompting for Turkish Offensive Language},
  author = {Han, Vesile and G{\"o}ztepeli, G{\"u}rkan and U{\u{g}}ur, Mert and G{\"o}k{\c{c}}ek, Utku},
  year   = {2026},
  note   = {CSE 484 / CSE 654 project, Team 10}
}
```
