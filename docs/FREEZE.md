# Method freeze

Frozen on 8 December 2026, before any method test label was read.

## Systems

- **BERTurk-750**: `dbmdz/bert-base-turkish-cased`, the fixed fine-tuning recipe
  in `src/offenseval_tr/finetune.py`, run *k* on subset *k* (seed 42 + k). The
  decision threshold is the 5-fold stratified out-of-fold threshold on those 750
  training tweets; archived final-model P(OFF) scores are thresholded, not
  retrained.
- **Gemma-2-9B-it / Qwen3-8B** (formal comparison): 8 examples + 742 threshold
  labels, `--scoring v2`, three few-shot runs each. Qwen3 runs include the
  Turkish system instruction because without it Qwen3 emits Markdown `**` and
  the option mass collapses to 0.37%; Gemma-2 uses the validated user-only
  prompt. This scaffold difference is recorded in the run JSON as
  `use_system`. The archived Gemma-2-9B v2 JSONs predate this field; a missing
  `use_system` means the user-only prompt (no system message).
- **Qwen3-14B / Gemma-4-12B** (extra analysis): same protocol, three runs.

## Frozen scoring

`--scoring v2`: "Cevap:" starts the assistant turn; bare and space-prefixed
answer tokens are both scored; the prompt has exactly one BOS; option logits are
recomputed in fp32 from the output-head input; only the last position is scored.
This is the archived paper method. `--scoring v3` is the scoring ablation
(Ablation C), adding the multi-token prefix search described in `docs/METHOD.md`;
it does not alter the archived v2 numbers. See `docs/METHOD.md`.

## Test protocol

1. Score the 3,528 test tweets once with the saved dev prompt examples, order
   seed and threshold. Test labels are not used.
2. Apply the saved BERTurk CV threshold to the saved final-model P(OFF) scores.
3. Run `scripts/evaluate_test.py` once. It reads test labels only for the final
   macro-F1 and the pre-specified paired bootstrap (10,000 resamples).

The formal rule is unchanged: BERTurk's mean over 10 runs must be at least 0.02
above the LLM's mean over 3 runs and the one-sided 95% bootstrap lower bound must
be above zero. Gemma-2-9B and Qwen3-8B decide the answer; Qwen3-14B and
Gemma-4-12B are extra analysis.
