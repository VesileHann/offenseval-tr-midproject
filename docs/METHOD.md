# Method

## Research question

With only 750 labelled tweets, does fine-tuning BERTurk give a higher macro-F1
on the official OffensEval-TR 2020 test set (3,528 tweets) than prompting an open
LLM (Gemma-2-9B-it or Qwen3-8B) that uses 750 tweets per run, with 8 as prompt
examples and the other 742 to choose a decision threshold?

**Falsification rule (fixed before method results).** The answer is “no” if,
against either LLM, BERTurk’s mean over 10 runs is not at least 0.02 higher than
the LLM’s mean over 3 runs, or a paired bootstrap test says the gap could be
chance (one-sided 95%; 10,000 resamples).

## Data

Official OffensEval-TR 2020 release. 31,756 training tweets are split,
stratified with seed 42, into 30,000 train and 1,756 dev. The 3,528 test tweets
are frozen. Subset *k* of size *n* uses seed `42 + k`; all systems use the same
saved subsets.

## Fine-tuning arm (implemented)

BERTurk (`dbmdz/bert-base-turkish-cased`) with a classification head. Tweets are
cut to 128 tokens; batch 16; learning rate 2e-5 with 10% warm-up; class-weighted
cross-entropy; 4 epochs or 400 updates, whichever is longer; no early stopping.
A run that predicts one class is reported, not rerun. Run *k* trains on subset
*k* with seed 42 + k. For the 750-label comparison the decision threshold is
chosen by stratified 5-fold cross-validation inside those 750 tweets: each fold
model scores its held-out tweets, and the threshold maximises macro-F1 on the
pooled out-of-fold scores. The final model is still trained on all 750. The
learning-curve sizes keep the fixed P(OFF) ≥ 0.5 rule unless
`--threshold cv` is passed. Code: `src/offenseval_tr/finetune.py`,
`scripts/run_finetune.py`.

## LLM arm (implemented)

The model never writes a free answer. The prompt contains Turkish instructions,
8 labelled examples (4 offensive, 4 not) and answer options `A) saldırgan`,
`B) saldırgan değil`. The archived v2 runs read the logits at the first answer
position and define

```
score(tweet) = log P(A) − log P(B)
```

A tweet is labelled offensive when `score > threshold`. The threshold maximises
macro-F1 on the 742 tweets of the same 750 that are not prompt examples. A
zero-shot run uses no examples and threshold 0. v2 is the paper's frozen
scorer. v3 is the scoring ablation (Ablation C): it adds a short greedy prefix
search before scoring A/B; it is described below.

The first three subsets are shared. BERTurk has seven additional subsets. Each run uses 750 labels to update weights and choose a decision threshold (BERTurk) or to
choose examples and a decision threshold (LLM).

## Secondary comparisons

- **Ablation A (done on dev):** BERTurk vs multilingual XLM-R-base, 750 labels,
  10 runs each, both thresholded at 0.5. Vocabulary, pretraining and architecture differ.
- **Ablation B (done on dev):** Gemma-2-9B with the task instruction and its
  `Examples:` header translated into English. The eight tweets, their order, the
  `Cevap:` answer cue, the 742-label threshold method and v2 scoring are
  unchanged. The archived English runs used A100/BF16, the Turkish runs T4/FP16.
- **Ablation C (done): multi-token answer search (v3).** Every few-shot model is
  rerun with the v3 scorer, which follows up to eight greedy prefix tokens until
  the A/B option mass reaches 0.5 or the top token is itself A/B, and recalibrates
  the threshold on the same 742 labels. 3 runs per model on dev and frozen test. The original four models changed from T4 to L4 for development and calibration.
- **Output-format diagnostic:** the first 100 test tweets are shown to each
  LLM in a zero-shot v2 prompt with no labels. We generate 8 tokens greedily and
  record the exact completion. This is a qualitative check, not proof of
  contamination.
- **Scale check (done, extra analysis):** Qwen3-8B/14B and Gemma-2-9B/Gemma-4-12B
  under the identical 8+742 protocol. This tests whether a stronger multilingual
  model closes the gap without fine-tuning. Gemma-4-26B-A4B was added as an
  additional exploratory scale check using the NF4 MoE-expert packing hook
  described above; it is not part of the four-model comparison.

**Formal comparison (decided 11 Nov 2026, before the test set opens).** The
falsification rule above is applied only to Gemma-2-9B-it and Qwen3-8B, the two
LLMs named in the proposal. Qwen3-14B and Gemma-4-12B were added after the first
dev results, so they are reported as extra analysis with the same metric and
bootstrap, but they do not decide the answer.

## Statistics

- **Training luck:** different 750-tweet samples and seeds. Report mean ± sd.
- **Test-set luck:** paired bootstrap over the 3,528 test tweets, 10,000
  resamples. The gap is real only if the one-sided 95% lower bound is above zero
  and the observed gap is at least 0.02.
- No setting is chosen on dev; dev is for code checks and development-set
  numbers. The test set opened only after methods were frozen.

## Scoring fix before the test run (v2, implemented 7 Dec 2026)

Dev diagnostics show that v1 scoring does not measure what we intended for
Gemma-2-9B: its scores take only ~35 distinct values (SD 0.26–0.29 vs 4–6 for the
newer models) and rank OFF below NOT on both the calibration and dev tweets
(AUC 0.26–0.46). The causes are in the scoring code, not the model:

1. "Cevap:" ends the *user* turn, so the first token the model wants in its own
   turn may be a formatting token, "Cevap" or a space-prefixed "▁A", not the bare "A".
2. Only the bare "A"/"B" tokens are scored.
3. The tokenizer adds special tokens to a prompt that the chat template already
   started with `<bos>`, giving Gemma models two `<bos>` tokens.
4. Logits come out of the model in bf16, which limits the score resolution.

The token diagnostic on the first 10 calibration prompts confirms the mechanism:
v1 puts only 1.65% mass on the scored bare `A`/`B` tokens and has two `<bos>`
tokens; v2 puts 0.27% on the bare letters but 77.5% on the `▁A`/`▁B` variants
that the model actually emits, with one `<bos>` (`results/diagnostics/`).
The model's top token under v2 is `▁B` at 0.89 on the first prompt.

`--scoring v2` fixes all four:

- "Cevap:" is written at the start of the assistant turn, so the next token is
  the answer; the prompt keeps exactly one BOS when the tokenizer has one.
- Qwen3 runs include the Turkish system instruction (the `SYSTEM` constant that
  the v1 prompt defined but never used). Without it Qwen3 starts with Markdown
  `**` and only 0.37% of the mass reaches the answer letters; with it the mass is
  100%. Gemma-2 runs keep the user-only prompt that the diagnostic validated.
- Bare and space-prefixed letters are scored together, deduplicating tokens that
  the tokenizer maps to the same id.
- Option logits are recomputed in fp32 from the final hidden state, with Gemma's
  logit soft-capping; the first batch checks them against the model's own logits.
- `log(P(A)+P(B))` under the full-vocabulary softmax is stored per calibration and
  dev tweet, so a run whose options get almost no mass is visible.

The threshold rule is unchanged: it still maximises macro-F1 on the 742
calibration tweets. `--shuffle` additionally shuffles the order of the 8 examples
(v1 always shows the 4 OFF examples first). The archived paper numbers use v2;
`--scoring v3` is the scoring ablation (Ablation C).

### Multi-token scoring (v3, Ablation C)

A model can emit Markdown emphasis, punctuation or an answer cue before the
actual A/B token. v3 follows the model's own greedy prefix for up to eight
tokens. At each position it recomputes the A/B option mass under the
full-vocabulary softmax. The first position whose A/B mass is at least 0.5, or
whose most likely token is already A/B, supplies `log P(A) − log P(B)`. If no
position reaches 0.5 and the top token is never A/B, the position with the
highest option mass is used and its low mass is written to the score CSV.
The threshold is recomputed on the same 742 calibration tweets for each run, and
the frozen test set is scored with the saved threshold. v3 is an ablation, not a
replacement for the primary v2 results. The code is `score_texts_multi` in
`src/offenseval_tr/llm.py`; the run and test CLIs expose
`--max-answer-tokens` and `--answer-mass-threshold`.

### 4-bit quantization of Gemma-4 MoE experts

For Gemma-4-12B and all other models, `BitsAndBytesConfig` replaces every
`nn.Linear` with a 4-bit NF4 linear layer (double quantization, bf16 compute).
Gemma-4-26B-A4B also has 30 MoE layers with 128 experts each; one layer stores
its expert weights in two custom 3-D `nn.Parameter` tensors
(`experts.gate_up_proj` and `experts.down_proj`, about 45.7 GB of bf16 in
total). bitsandbytes does not touch those parameters, so the stock loader needs
roughly 48 GB of GPU memory and cannot fit on an L4.

`src/offenseval_tr/moe_quant.py` adds a preprocessing hook to the transformers
bitsandbytes loader, active only while `gemma-4-26b-a4b` is loaded. Each
expert tensor is packed per 64-value block into NF4 indices and fp32 block
absmax, using the same 16 NF4 levels, block size and nibble order as
bitsandbytes' `quantize_4bit` (verified byte-for-byte against bitsandbytes
on a random tensor). The packed bytes replace the 3-D parameter and the block
absmax is stored as a persistent buffer; all other weights keep the standard
nf4/double-quant path. During inference `Gemma4TextExperts.forward` is replaced
by a version that dequantizes only each routed expert through the bitsandbytes
CUDA kernel and performs the same gate/up/down computation. On an L4 the 26B
model loads with this hook in about 140 s and peaks at about 20 GB VRAM at
batch 16 (instead of failing during loading). The remaining quantitative
comparison tables in the paper use the four models that fit the original
24 GB budget; the 26B runs are archived as an additional exploratory model.

The BERTurk side gets the matching fairness fix: for the 750-label comparison its
threshold is selected by 5-fold out-of-fold predictions on the same 750 tweets,
not fixed at 0.5. The LLM never sees dev labels when choosing its threshold; the
fine-tuned model no longer does either.

The pre-test protocol was completed in order: (1) run
`scripts/diagnose_option_tokens.py` for each model and check the option mass and
BOS count; (2) rerun the four LLMs on dev with `--scoring v2` (three few-shot
runs plus zero-shot, with shuffled order where noted); (3) rerun BERTurk at 750
labels with `--threshold cv`; (4) freeze v2 because the option mass was no
longer near zero, and report v1 and v2 side by side. Test labels were untouched
throughout.

## Freeze and test scoring (8 Dec 2026)

The diagnostic above fixes the archived method before any test label is read:
v2 scoring and the 5-fold out-of-fold BERTurk threshold are frozen. (v3
multi-token scoring was added later as the scoring ablation, Ablation C; it does
not replace the archived v2 results.) Test tweets were scored once with the saved dev
prompts, examples and thresholds; no test label was used to choose a prompt,
example, threshold or model.

- LLM test: `scripts/run_llm_test.py` (same examples/order, saved threshold,
  v2 scoring) writes `*_test_scores.csv`.
- Fine-tuned test: the saved final-model P(OFF) scores are thresholded with the
  run's CV threshold.
- Evaluation: `scripts/evaluate_test.py` computes macro-F1 and the pre-specified
  paired bootstrap; the test labels are read only there.

The test-set decision uses BERTurk (10 runs) against Gemma-2-9B and Qwen3-8B
(3 runs each), as fixed on 11 Nov 2026. Qwen3-14B and Gemma-4-12B remain extra
analysis.

## Matched development follow-up

The matched Gemma-2-9B follow-up used one L4, BF16 and batch 8 for all six
development runs. With first-position scoring, English averaged 0.7775 and
Turkish 0.7764. The paired gap was +0.0011 (95% interval −0.0074 to +0.0097).
Within the same forward passes, prefix search changed one Turkish prediction
and four English predictions out of 5,268 per language after recalibration.
The original frozen comparison is unchanged.
See [the matched summary](../results/matched/summary.json).
