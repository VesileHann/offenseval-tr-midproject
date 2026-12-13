# Paper numbers (frozen test)

Frozen after the method freeze. Numbers come from `results/test_summary.json`,
`results/test_summary_v3.json` and `results/summary.json`; do not hand-edit the
generated files.

## Test macro-F1

| System | Test macro-F1 | Spread | Runs |
|---|---:|---|---:|
| BERTurk-750, 5-fold CV threshold | 0.7613 | sd 0.0115, 95% CI [0.7472, 0.7751] | 10 |
| Gemma-2-9B, v2 few-shot | 0.7706 | sd 0.0068, 95% CI [0.7545, 0.7862] | 3 |
| Qwen3-8B, v2 + system | 0.7176 | sd 0.0056, 95% CI [0.7015, 0.7335] | 3 |
| Qwen3-14B, v2 + system | 0.7640 | sd 0.0070, 95% CI [0.7469, 0.7807] | 3 |
| Gemma-4-12B, v2 | 0.7929 | sd 0.0167, 95% CI [0.7772, 0.8081] | 3 |
| TF-IDF + LR, 30,000 labels | 0.7626 | 95% CI [0.7454, 0.7793] | deterministic |

## Formal comparison

Pre-specified rule: BERTurk’s mean must be at least 0.02 above the LLM’s mean
and the one-sided 95% paired-bootstrap lower bound must be above zero.

| Comparison | Gap | One-sided lower 95% | Win rate | Rule |
|---|---:|---:|---:|---|
| BERTurk − Gemma-2-9B | −0.0093 | −0.0220 | 0.114 | fails |
| BERTurk − Qwen3-8B | +0.0437 | +0.0313 | 1.000 | passes |
| BERTurk − Qwen3-14B | −0.0027 | −0.0158 | 0.376 | fails |
| BERTurk − Gemma-4-12B | −0.0316 | −0.0440 | 0.000 | fails |

**Current answer:** the “BERTurk beats both proposal LLMs” claim is false. BERTurk
beats Qwen3-8B by 0.044 but does not beat Gemma-2-9B by 0.02; the formal answer
is no. Qwen3-14B (0.764) and Gemma-4-12B (0.793) also sit above BERTurk, while
Qwen3-8B (0.718) is the only LLM below it.

## Dev macro-F1, v2 scoring

| System | Mean ± sd | Runs |
|---|---:|---:|
| Gemma-2-9B | 0.777 ± 0.005 | 3 |
| Qwen3-8B + system | 0.724 ± 0.007 | 3 |
| Qwen3-14B + system | 0.778 ± 0.006 | 3 |
| Gemma-4-12B | 0.777 ± 0.012 | 3 |
| BERTurk-750, CV threshold | 0.767 ± 0.015 | 10 |

## Method text to use

- Scoring: assistant-turn `Cevap:` prefix; both bare and space-prefixed answer
  tokens; one BOS; fp32 option logits from the output-head input. The archived
  paper uses v2, which scores only the last position. v3 can follow up to eight
  prefix tokens and is not used in the archived tables.
- Qwen3 runs include the Turkish system instruction because otherwise Qwen3
  emits Markdown `**` and the option mass collapses to 0.37%.
- BERTurk inference speed: 0.674 s per 1,000 dev tweets on the L4 (fp16, batch
  16, max length 128; mean of three passes; `results/timing_berturk.json`).
- BERTurk-750 threshold: 5-fold out-of-fold threshold on the same 750 tweets.
- Test labels were read only in `scripts/evaluate_test.py`.

## Ablation B (dev, Gemma-2-9B)

| Instruction language | Macro-F1 | OFF F1 | NOT F1 | Runs |
|---|---:|---:|---:|---:|
| Turkish | 0.7773 ± 0.0050 | 0.6430 | 0.9116 | 3 |
| English | 0.7771 ± 0.0081 | 0.6403 | 0.9139 | 3 |

Difference (English − Turkish): **−0.0002**, 95% interval **[−0.0089, +0.0083]**;
includes zero. Only the instruction and its `Examples:` header change; examples,
order, cue, calibration labels, threshold rule and v2 scoring are fixed.

## v3 multi-token check (post-hoc)

| Model | Dev mean ± sd | Test mean |
|---|---:|---:|
| Qwen3-8B | 0.725 ± 0.007 (3 runs) | 0.719 ± 0.005 (3 runs) |
| Gemma-2-9B | 0.776 ± 0.004 (3 runs) | 0.770 ± 0.005 (3 runs) |
| Qwen3-14B | 0.778 ± 0.007 (3 runs) | 0.764 ± 0.006 (3 runs) |
| Gemma-4-12B | 0.774 ± 0.014 (3 runs) | 0.796 ± 0.018 (3 runs) |

v3 follows up to eight prefix tokens; on the final prompts it selects position 0
in almost all cases. It was introduced after the v2 test results and is reported
as a robustness check, not as a replacement for the pre-specified v2 result.
Source: `results/llm/<model>/fewshot_v3_run{1,2,3}.json` for the development and
calibration means; `results/test_summary_v3.json` for the test means.

## Contamination check (first 100 test tweets)

All four models returned an A/B label on 100/100 completions after optional
Markdown emphasis; no completion contained the full test tweet. Agreement with
the gold label: Gemma-2-9B 65/100, Qwen3-8B 74/100, Qwen3-14B 77/100,
Gemma-4-12B 85/100. This is a qualitative check, not proof that pretraining data
did not include OffensEval-TR.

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
   strongest test system is Gemma-4-12B, not BERTurk.
