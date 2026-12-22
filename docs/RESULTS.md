# Results

Dev results are on the 1,756-tweet dev set; frozen-test method results are now
reported alongside the deterministic baseline. `results/summary.json` holds the
dev aggregates and `results/test_summary.json` holds the test macro-F1 and
paired-bootstrap comparisons.

The v1 LLM runs are archived and kept separate because they measured the wrong
answer tokens. The archived paper uses v2 scoring (assistant-turn answer prefix,
letter-token variants, one BOS, fp32 option logits), the Qwen3 system instruction
when needed, and a 5-fold-CV threshold for BERTurk-750. All primary and
scale-check test runs are complete, including the exploratory Gemma-4-26B-A4B
runs with NF4-packed MoE experts. v3 multi-token scoring is implemented and
archived as the scoring ablation (Ablation C); it does not replace the primary v2
results. The v3 run files are under `results/llm/<model>/fewshot_v3_run*` and the
test summary is `results/test_summary_v3.json`.

The v2 calibration, development and frozen-test score files are archived under
`results/llm/<model>/`; each run JSON also records the threshold and F1 values.

Token diagnostic on 10 Gemma-2-9B calibration prompts
(`results/diagnostics/option_tokens_gemma-2-9b.json`):

| Scoring | Scored option mass | Bare-letter mass | `<bos>` count |
|---|---:|---:|---:|
| v1 (bare `A`/`B`) | 1.65% | 1.65% | 2 |
| v2 (`▁A`/`▁B` variants) | **77.5%** | 0.27% | 1 |

The model emits the space-prefixed sentencepiece tokens (`▁A` id 586, `▁B` id
599), not the bare letter ids (235280 / 235305). v1 therefore scored the wrong
tokens; v2 fixes the measurement before any test run.

On Gemma-2-9B few-shot run 1 the score geometry changes completely:

| Scoring | Distinct dev scores | Score SD | ROC-AUC | Dev macro-F1 |
|---|---:|---:|---:|---:|
| v1 | ~35 | 0.26–0.29 | < 0.5 | 0.502 |
| v2 | 1,756 / 1,756 | 3.62 | 0.889 | **0.783** |

v2 mean score is +2.74 on OFF and −2.98 on NOT; the median option mass is 85.6%
and only 1.5% of dev tweets are below 0.5. This is the scale the score was meant
to have.

Archived v2 development results (calibration threshold chosen on 742 labels):

| System | Run 1 | Run 2 | Run 3 | Mean ± sd | Thresholds |
|---|---:|---:|---:|---:|---|
| Gemma-2-9B | 0.783 | 0.776 | 0.773 | **0.777 ± 0.005** | 0.55 / 3.63 / 4.38 |
| Qwen3-8B + system | 0.719 | 0.733 | 0.722 | **0.724 ± 0.007** | 2.39 / −0.96 / 6.06 |
| Qwen3-14B + system | 0.781 | 0.772 | 0.782 | **0.778 ± 0.006** | 7.13 / 3.06 / 3.94 |
| Gemma-4-12B | 0.790 | 0.775 | 0.767 | **0.777 ± 0.012** | −3.97 / 5.20 / −3.21 |
| Gemma-4-26B-A4B (NF4 experts, exploratory) | 0.832 | 0.828 | 0.816 | **0.825 ± 0.008** | 4.98 / −2.05 / 4.94 |

The v1 Gemma row (0.500 ± 0.048) is not comparable; it scored the bare letter
tokens. The v2 dev means are Gemma-2 0.777, Qwen3-8B 0.724, Qwen3-14B 0.778,
Gemma-4-12B 0.777, Gemma-4-26B-A4B 0.825 (exploratory), and BERTurk-750 0.767.
All test runs are complete.

Qwen3-8B exposed the same class of bug in its own formatting: without a system
instruction, after `Cevap:` its top token is `Ġ**` at 99.7% and the option mass
is 0.37%. Adding the existing Turkish system instruction moves 100% of the mass
to `ĠA`/`ĠB` (`results/diagnostics/qwen3-8b_prefix_probe.json`). Qwen3 runs
therefore include the system message; Gemma-2 uses the user-only v2 prompt that
was already validated. This is a prompt-scaffold difference, disclosed in the
method.

| Qwen3-8B prompt | Option mass | Top token |
|---|---:|---|
| v2, no system | 0.37% | `Ġ**` 99.7% |
| v2 + system | **100%** | `ĠB` 96.3% |

**v3 multi-token scoring (Ablation C).** `score_texts_multi` follows the
model's greedy prefix for up to eight tokens and accepts the first position
whose A/B option mass is at least 0.5 or whose top token is already A/B. This is
the general fix for an answer that appears after Markdown or an answer cue. On
development, v3 scores **0.725 ± 0.007** for Qwen3-8B and **0.776 ± 0.004** for
Gemma-2-9B, close to v2 (0.724 and 0.777). A three-run v3 test pass for Qwen3-8B
scores **0.719 ± 0.005** and Gemma-2-9B scores **0.770 ± 0.005**. The same v3
ablation on the two scale-check models gives **0.764 ± 0.006** for Qwen3-14B and
**0.796 ± 0.018** for Gemma-4-12B on test (dev **0.778 ± 0.007** and
**0.774 ± 0.014**). The pre-specified v2 result remains primary; the v3 ablation
is reported separately in the paper and below. The run files are
`results/llm/<model>/fewshot_v3_run*`; the test summary is
`results/test_summary_v3.json`.

## Frozen-test baseline

| System | Test macro-F1 | Spread | OFF precision | OFF recall |
|---|---:|---|---:|---:|
| Always “not offensive” | 0.444 | deterministic | — | 0.000 |
| TF-IDF + LR, 750 labels | 0.620 | sd 0.012 over 10 samples | — | — |
| TF-IDF + LR, 30,000 labels | **0.763** | 95% CI [0.745, 0.779] | 0.589 | 0.673 |

Test curve means at 250 / 750 / 2,000 / 6,000 / 30,000: 0.549 / 0.620 / 0.677 /
0.727 / 0.763.

## Frozen-test method results

| System | Test macro-F1 | Spread | Runs |
|---|---:|---|---:|
| BERTurk-750, 5-fold CV threshold | **0.761** | sd 0.012, 95% CI [0.747, 0.775] | 10 |
| Gemma-2-9B, v2 few-shot | **0.771** | sd 0.007, 95% CI [0.754, 0.786] | 3 |
| Qwen3-8B, v2 + system prompt | **0.718** | sd 0.006, 95% CI [0.701, 0.734] | 3 |
| Qwen3-14B, v2 + system prompt | **0.764** | sd 0.007, 95% CI [0.747, 0.781] | 3 |
| Gemma-4-12B, v2 | **0.793** | sd 0.017, 95% CI [0.777, 0.808] | 3 |
| Gemma-4-26B-A4B, v2 (NF4 expert packing, exploratory) | **0.819** | sd 0.009, 95% CI [0.805, 0.833] | 3 |

BERTurk's CV thresholds vary by seed (0.014–0.602); the archived final-model
P(OFF) scores are unchanged, only the decision rule is calibrated.

**Pre-specified comparison vs Gemma:** BERTurk − Gemma = **−0.009**, one-sided
95% lower bound **−0.022**, BERTurk wins on 11.4% of bootstrap resamples. The
0.02-gap rule **fails**.

**Pre-specified comparison vs Qwen3-8B:** BERTurk − Qwen = **+0.044**, one-sided
95% lower bound **+0.031**, BERTurk wins on 100% of bootstrap resamples. The
0.02-gap rule **passes**.

The formal answer is therefore **no**: BERTurk beats Qwen3-8B but does not beat
Gemma-2-9B, the other proposal LLM.

**Scale check (extra):** Qwen3-14B scores **0.764 ± 0.007** (BERTurk − Qwen3-14B =
−0.003, lower −0.016, wins 0.376, fails) and Gemma-4-12B scores **0.793 ± 0.017**
(BERTurk − Gemma-4 = −0.032, lower −0.044, wins 0.000, fails). The exploratory
Gemma-4-26B-A4B, run with NF4 packing of its MoE expert tensors, scores
**0.819 ± 0.009** (BERTurk − 26B = −0.0575, lower −0.0687, wins 0.000, fails).
All three exploratory models scored above BERTurk on average. The paired
95% intervals for BERTurk minus the LLM include zero for Qwen3-14B
[−0.018, +0.013] and exclude it for Gemma-4-12B [−0.046, −0.017] and
Gemma-4-26B-A4B [−0.071, −0.044]. Resampling runs as well as tweets
gave the same conclusions.

## Dev: no-fine-tuning arm (archived v1 scoring)

The archived v1 table is kept for comparison only; the v2 dev means are in the
table above and the frozen test results are authoritative.

| System | Zero-shot | Run 1 | Run 2 | Run 3 | Mean ± sd | Δ calibration |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 0.162 | 0.637 | 0.658 | 0.591 | 0.628 ± 0.034 | +0.466 |
| Gemma-2-9B | 0.412 | 0.502 | 0.547 | 0.452 | 0.500 ± 0.048 | +0.088 |
| Qwen3-14B | 0.171 | 0.779 | 0.778 | 0.762 | 0.773 ± 0.009 | +0.602 |
| Gemma-4-12B | **0.763** | 0.797 | 0.791 | 0.783 | **0.790 ± 0.007** | +0.027 |

Thresholds chosen on 742 labels: Qwen3-8B 3.13/2.75/2.50; Gemma-2-9B
0.63/0.25/0.88; Qwen3-14B 4.31/4.69/7.50; Gemma-4-12B −5.00/−4.13/−5.13.

## Dev: fine-tuning arm

| System | Labels | Runs | Mean ± sd | Min–max | OFF recall |
|---|---:|---:|---:|---:|---:|
| BERTurk | 250 | 10 | 0.680 ± 0.052 | 0.585–0.746 | 0.38 |
| BERTurk | 750 | 10 | **0.767 ± 0.015** | 0.744–0.793 | 0.64 |
| BERTurk | 2,000 | 10 | 0.793 ± 0.006 | 0.784–0.800 | 0.65 |
| BERTurk | 6,000 | 3 | 0.806 ± 0.004 | 0.802–0.810 | 0.62 |
| BERTurk | 30,000 | 3 | 0.832 ± 0.003 | 0.829–0.834 | 0.68 |
| XLM-R-base (Ablation A) | 750 | 10 | 0.670 ± 0.025 | 0.629–0.697 | 0.43 |

No run predicted a single class. **Ablation A** (same 10 subsets of 750, same
seeds and training settings; both encoders use a fixed 0.5 threshold, so the
comparison is threshold-matched): BERTurk − XLM-R-base = +0.097; paired bootstrap
over the 1,756 dev tweets, 10,000 resamples, run-averaged: 95% CI
[+0.080, +0.116], BERTurk wins on 100% of resamples. Training time per run on one L4: 35 s at 750
labels, about 29 min at 30,000 (1,657–1,724 s; `timing.train_s`) because the three
30,000-label runs shared one L4; alone a run takes about 11 min (7,500 updates at
the 0.087 s/update measured at 750 labels).

## Interpretation

- In the v1 diagnostic, Qwen3-8B was worse than Gemma-2-9B zero-shot and then
  overtook it after calibration. Under v2, Gemma-2-9B (0.777) remains above
  Qwen3-8B (0.724); the v1 zero-shot numbers are archived and are not used in the
  final comparison.
- Gemma-4-12B is the strongest of the four original-scale no-fine-tuning systems
  under v2: 0.777 dev and 0.793 test, above the full-data TF-IDF baseline. Its
  v1 zero-shot (0.763) and calibrated (0.790) numbers are archived. The
  exploratory Gemma-4-26B-A4B (NF4 MoE-expert packing) is higher still: 0.825
  dev and 0.819 test.
- Tokenizer fertility does not explain the ranking. On 500 dev tweets: Qwen3 37.9,
  Gemma-2 32.5, Gemma-4 32.3 tokens/tweet. Qwen3-8B is below Gemma-2-9B despite
  its longer tokenization, so tokenization may affect speed but not the ordering.
- Plausible remaining causes are pretraining language and score geometry; both
  are confounded with alignment. This is a hypothesis, not a controlled
  language-pretraining ablation.

## Throughput

See `README.md`, `results/paper_analysis.json` and
`results/timing_berturk.json`. BERTurk inference over the 1,756 dev tweets
takes 1.18 s (about 1,484 tweets/s; fp16, batch 16, 128 tokens; L4), and the four primary v2 LLMs score 0.66–1.72 tweets/s on T4 GPUs. Gemma-4-26B-A4B needs roughly 48 GB of GPU memory with
the stock bitsandbytes loader because its MoE expert parameters are not
quantized by bitsandbytes. The `moe_quant.py` hook packs those experts in NF4
blocks; on an L4 it loads in about 140 s, peaks at about 20.6 GB VRAM at batch
16 and scores a dev pass in about 460 s (3.8 tweets/s).

- On frozen test, fine-tuned BERTurk (0.761) is above Qwen3-8B (0.718) but below
  Gemma-2-9B (0.771), Qwen3-14B (0.764) and Gemma-4-12B (0.793). The formal
  “beats both proposal LLMs” rule fails; BERTurk beats only Qwen3-8B.
- On development, BERTurk at 750 labels (0.767) scored close to TF-IDF at 30,000 (0.763). The curve flattens after
  2,000 labels, and run-to-run spread is largest at 250.

## Status

All primary analyses, Ablation A, Ablation B, Ablation C (v3 multi-token
scoring), the contamination check, frozen test scoring and the paired bootstrap
are complete. No archived result has been silently replaced.

## Archived Ablation B: instruction language

The English-instruction run keeps the eight Turkish tweets, their order, the
`Cevap:` answer cue, the 742 calibration labels, the threshold rule and v2
scoring unchanged; only the task instruction and its `Examples:` header are
translated. On dev, English instructions score **0.7771 ± 0.0081** macro-F1
(OFF 0.6403, NOT 0.9139) over 3 runs, against **0.7773 ± 0.0050** for Turkish.
The paired difference (English minus Turkish) is **−0.0002**, with a 95%
interval **[−0.0089, +0.0083]**; the interval includes zero. The Turkish T4/FP16 and English A100/BF16 runs also differ in batch size. The row is in Table 3;
per-run JSON and score files are `results/llm/gemma-2-9b/fewshot_v2_en_run*.json`;
the summary is `results/ablation_b_summary.json`.

## Ablation C: multi-token answer search (v3)

For the original four models, calibration and development changed from T4/FP16 to L4/BF16. Even at position zero scores can change. The v3 scorer follows the model's greedy prefix for up to eight tokens and
accepts the first position whose A/B option mass reaches 0.5, or whose top token
is already A/B. The threshold is recalibrated on the same 742 calibration tweets
for each run. On the four original models, the answer is at position 0 for 1,756/1,756
dev tweets on Qwen3-8B, Qwen3-14B and Gemma-4-12B; Gemma-2-9B uses a later
position on only a handful of tweets (up to 24 of 1,756 in run 3). The
exploratory Gemma-4-26B-A4B also answers at position 0 on all dev and test
tweets in all runs, so its v3 scores and predictions are identical to v2. The
results stay close to v2:

| System | v2 dev | v3 dev | v2 test | v3 test |
|---|---:|---:|---:|---:|
| Gemma-2-9B | 0.777 ± 0.005 | 0.776 ± 0.004 | 0.771 ± 0.007 | 0.770 ± 0.005 |
| Qwen3-8B | 0.724 ± 0.007 | 0.725 ± 0.007 | 0.718 ± 0.006 | 0.719 ± 0.005 |
| Qwen3-14B | 0.778 ± 0.006 | 0.778 ± 0.007 | 0.764 ± 0.007 | 0.764 ± 0.006 |
| Gemma-4-12B | 0.777 ± 0.012 | 0.774 ± 0.014 | 0.793 ± 0.017 | 0.796 ± 0.018 |
| Gemma-4-26B-A4B (exploratory) | 0.825 ± 0.008 | 0.825 ± 0.008 | 0.819 ± 0.009 | 0.819 ± 0.009 |

The paired test comparisons under v3 give the same decisions as v2: BERTurk
passes only against Qwen3-8B (gap +0.043, one-sided lower bound +0.030) and
fails against Gemma-2-9B (−0.008, −0.021), Qwen3-14B (−0.003, −0.016) and
Gemma-4-12B (−0.035, −0.047). The v3 run files are
`results/llm/<model>/fewshot_v3_run*`; the test summary is
`results/test_summary_v3.json`.

## Contamination check

We gave each LLM the first 100 test tweets in a zero-shot v2 prompt, with no
labels or examples, and generated eight tokens greedily. After optional Markdown
emphasis, all five models began with an A/B label on 100/100 tweets. Agreement
with the gold label was 65/100 for Gemma-2-9B, 74/100 for Qwen3-8B, 77/100 for
Qwen3-14B, 85/100 for Gemma-4-12B and 85/100 for the exploratory Gemma-4-26B-A4B.
No completion contained the full input tweet. This is a qualitative check: it
shows that these models do not reproduce the test inputs verbatim, but it cannot
prove that OffensEval-TR was absent from pretraining. Files:
`results/contamination/*.json`; summary: `results/contamination/summary.json`.

## Matched development follow-up

The matched Gemma-2-9B follow-up used one L4, BF16 and batch 8 for all six
development runs. With first-position scoring, English averaged 0.7775 and
Turkish 0.7764. The paired gap was +0.0011 (95% interval −0.0074 to +0.0097).
Within the same forward passes, prefix search changed one Turkish prediction
and four English predictions out of 5,268 per language after recalibration.
The original frozen comparison is unchanged.
See [the matched summary](../results/matched/summary.json).
