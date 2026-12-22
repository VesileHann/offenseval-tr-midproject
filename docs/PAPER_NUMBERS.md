# Paper numbers (frozen test)

The frozen test results come from `results/test_summary.json`,
`results/summary.json` and `results/baseline/test_curve.json`.

## Test macro-F1

| System | Test macro-F1 | Spread | Runs |
|---|---:|---|---:|
| BERTurk-750, 5-fold CV threshold | 0.7613 | sd 0.0115, 95% CI [0.7472, 0.7751] | 10 |
| Gemma-2-9B, v2 few-shot | 0.7706 | sd 0.0068, 95% CI [0.7545, 0.7862] | 3 |
| Qwen3-8B, v2 + system | 0.7176 | sd 0.0056, 95% CI [0.7015, 0.7335] | 3 |
| Qwen3-14B, v2 + system | 0.7640 | sd 0.0070, 95% CI [0.7469, 0.7807] | 3 |
| Gemma-4-12B, v2 | 0.7929 | sd 0.0167, 95% CI [0.7772, 0.8081] | 3 |
| Gemma-4-26B-A4B, v2 (NF4 expert packing, exploratory) | 0.8188 | sd 0.0093, 95% CI [0.8046, 0.8329] | 3 |
| TF-IDF + LR, 750 labels | 0.6201 | sd 0.0120 | 10 |
| TF-IDF + LR, 30,000 labels | 0.7626 | 95% CI [0.7454, 0.7793] | deterministic |

The matched TF-IDF comparison was post hoc. BERTurk gained 0.1413
(paired 95% interval +0.1278 to +0.1550).

## Test comparisons

Only Gemma-2-9B and Qwen3-8B determine RQ1. The last three rows are exploratory.
Under the pre-specified rule, BERTurk’s mean must be at least 0.02 above the LLM’s mean
and the one-sided 95% paired-bootstrap lower bound must be above zero.

| Comparison | Gap | One-sided lower 95% | Win rate | Rule |
|---|---:|---:|---:|---|
| BERTurk − Gemma-2-9B | −0.0093 | −0.0220 | 0.114 | fails |
| BERTurk − Qwen3-8B | +0.0437 | +0.0313 | 1.000 | passes |
| BERTurk − Qwen3-14B | −0.0027 | −0.0158 | 0.376 | fails |
| BERTurk − Gemma-4-12B | −0.0316 | −0.0440 | 0.000 | fails |
| BERTurk − Gemma-4-26B-A4B | −0.0575 | −0.0687 | 0.000 | fails |

**Current answer:** the “BERTurk beats both proposal LLMs” claim is false. BERTurk
beats Qwen3-8B by 0.044 but does not beat Gemma-2-9B by 0.02; the formal answer
is no. Qwen3-14B (0.764) and Gemma-4-12B (0.793) also sit above BERTurk, while
Qwen3-8B (0.718) is the only LLM below it. The exploratory Gemma-4-26B-A4B
(NF4-packed MoE experts) is highest at 0.819.

## Dev macro-F1, v2 scoring

| System | Mean ± sd | Runs |
|---|---:|---:|
| Gemma-2-9B | 0.777 ± 0.005 | 3 |
| Qwen3-8B + system | 0.724 ± 0.007 | 3 |
| Qwen3-14B + system | 0.778 ± 0.006 | 3 |
| Gemma-4-12B | 0.777 ± 0.012 | 3 |
| Gemma-4-26B-A4B (NF4 experts, exploratory) | 0.825 ± 0.008 | 3 |
| BERTurk-750, CV threshold | 0.767 ± 0.015 | 10 |

## Method text to use

- Scoring: assistant-turn `Cevap:` prefix; both bare and space-prefixed answer
  tokens; one BOS; fp32 option logits from the output-head input. The archived
  paper uses v2, which scores only the last position. v3 (Ablation C) can follow
  up to eight prefix tokens and is reported separately.
- Qwen3 runs include the Turkish system instruction because otherwise Qwen3
  emits Markdown `**` and the option mass collapses to 0.37%.
- BERTurk inference speed: 0.674 s per 1,000 dev tweets on the L4 (fp16, batch
  16, max length 128; mean of three passes; `results/timing_berturk.json`).
- BERTurk-750 threshold: 5-fold out-of-fold threshold on the same 750 tweets.
- Test labels were read only in `scripts/evaluate_test.py`.

## v2 calibration check (archived scores)

| Model | Calibration AUC | Dev F1, τ = 0 | Dev F1, calibrated |
|---|---:|---:|---:|
| Gemma-2-9B | 0.867 | 0.704 | 0.777 |
| Qwen3-8B | 0.832 | 0.699 | 0.724 |
| Qwen3-14B | 0.874 | 0.774 | 0.778 |
| Gemma-4-12B | 0.882 | 0.761 | 0.777 |

AUC is on the 742 calibration tweets; dev F1 is the mean over three runs.
Source: `results/llm/<model>/fewshot_v2_run*_{cal,dev}_scores.csv`.

## Archived Ablation B (dev, Gemma-2-9B)

| Instruction language | Macro-F1 | OFF F1 | NOT F1 | Runs |
|---|---:|---:|---:|---:|
| Turkish | 0.7773 ± 0.0050 | 0.6430 | 0.9116 | 3 |
| English | 0.7771 ± 0.0081 | 0.6403 | 0.9139 | 3 |

Difference (English − Turkish): **−0.0002**, 95% interval **[−0.0089, +0.0083]**;
includes zero. The archived runs also changed GPU, precision and batch size. Within the prompt only the instruction and header change. The examples,
order, cue, calibration labels, threshold rule and v2 scoring are fixed.

## Ablation C: multi-token scoring (v3)

The four primary development configurations moved from T4 to L4. Interpret these comparisons as robustness checks. v3 follows up to eight greedy prefix tokens until the A/B option mass reaches
0.5 or the top token is A/B, and recalibrates the threshold on the same 742
labels. Numbers come from `results/llm/<model>/fewshot_v3_run{1,2,3}.json`,
`results/test_summary_v3.json`, and `docs/RESULTS.md`.

| System | v2 dev | v3 dev | v2 test | v3 test |
|---|---:|---:|---:|---:|
| Gemma-2-9B | 0.777 ± 0.005 | 0.776 ± 0.004 | 0.771 ± 0.007 | 0.770 ± 0.005 |
| Qwen3-8B | 0.724 ± 0.007 | 0.725 ± 0.007 | 0.718 ± 0.006 | 0.719 ± 0.005 |
| Qwen3-14B | 0.778 ± 0.006 | 0.778 ± 0.007 | 0.764 ± 0.007 | 0.764 ± 0.006 |
| Gemma-4-12B | 0.777 ± 0.012 | 0.774 ± 0.014 | 0.793 ± 0.017 | 0.796 ± 0.018 |
| Gemma-4-26B-A4B (exploratory) | 0.825 ± 0.008 | 0.825 ± 0.008 | 0.819 ± 0.009 | 0.819 ± 0.009 |

The paired v3 test comparisons give the same decisions as v2: BERTurk passes
only against Qwen3-8B (gap +0.0428, one-sided lower bound +0.0301) and fails
against Gemma-2-9B (−0.0084, −0.0209), Qwen3-14B (−0.0026, −0.0159) and
Gemma-4-12B (−0.0350, −0.0471).

## Contamination check (first 100 test tweets)

All five models returned an A/B label on 100/100 completions after optional
Markdown emphasis; no completion contained the full test tweet. Agreement with
the gold label: Gemma-2-9B 65/100, Qwen3-8B 74/100, Qwen3-14B 77/100,
Gemma-4-12B 85/100 and Gemma-4-26B-A4B 85/100. This is a qualitative check, not
proof that pretraining data did not include OffensEval-TR.

## Gemma-4-26B-A4B (exploratory)

The 26B model was run on an L4 using the NF4 MoE-expert packing hook
(`src/offenseval_tr/moe_quant.py`). Its v2 dev macro-F1 is 0.825 ± 0.008 and
frozen-test macro-F1 0.819 ± 0.009 (3 runs each); v3 is identical because every
answer is at position 0. Its archived v1 zero-shot dev score is 0.7826. Its
first-100 contamination check returned 100/100 exact A/B, 85/100 agreeing with
the gold label.

## Resolved claim checks

1. “BERTurk beats both proposal LLMs” is false: it beats Qwen3-8B but not
   Gemma-2-9B.
2. Gemma-2-9B dev is 0.777 after the token-scoring fix; the archived v1 value
   was 0.500.
3. Gemma-2-9B test is 0.771.
4. Qwen3-8B dev is 0.724 with the system prompt; the archived v1 value was
   0.628.
5. The frozen test table replaces the earlier placeholder text.
6. Qwen3-14B test 0.764 and Gemma-4-12B test 0.793 sit above BERTurk; the
   strongest of the four original additional systems is Gemma-4-12B. The
   exploratory Gemma-4-26B-A4B reaches 0.819 on test.

## Matched development follow-up

The matched Gemma-2-9B follow-up used one L4, BF16 and batch 8 for all six
development runs. With first-position scoring, English averaged 0.7775 and
Turkish 0.7764. The paired gap was +0.0011 (95% interval −0.0074 to +0.0097).
Within the same forward passes, prefix search changed one Turkish prediction
and four English predictions out of 5,268 per language after recalibration.
The original frozen comparison is unchanged.
See [the matched summary](../results/matched/summary.json).
