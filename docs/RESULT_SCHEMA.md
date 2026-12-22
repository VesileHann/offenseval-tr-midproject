# Result schema

Every LLM run writes one JSON and one score CSV under
`results/llm/<model>/`. The file name is `fewshot_run<k>.json` (v1),
`fewshot_v2_run<k>.json` (v2), `fewshot_v3_run<k>.json` (v3), or the same with
`_shuf` for shuffled example order and `_en` for the English-instruction
ablation; zero-shot runs replace `fewshot` with `zeroshot`. Score files add
`_dev_scores.csv` or `_cal_scores.csv`.

```json
{
  "model": "gemma-4-12b",
  "mode": "fewshot",
  "run": 3,
  "n_dev": 1756,
  "scoring": "v2",
  "shuffled_examples": false,
  "example_order_seed": null,
  "answer_prefix": "Cevap:",
  "use_system": true,
  "instruction_language": "tr",
  "option_ids": {"A": [235274, 235258], "B": [235303]},
  "answer_mass_threshold": 0.5,
  "max_answer_tokens": 8,
  "dev_answer_positions": {"0": 1740, "1": 16},
  "threshold": -4.125,
  "cal_macro_f1": 0.8030,
  "dev_macro_f1": 0.7905,
  "cal_option_mass": {"median_log": -0.31, "share_below_0.5": 0.02},
  "dev_option_mass": {"median_log": -0.28, "share_below_0.5": 0.01},
  "timing": {
    "load_s": 92.0,
    "cal_s": 227.1,
    "dev_s": 531.0,
    "cal_tokens": 0,
    "dev_tokens": 0,
    "dev_tweets_per_s": 3.31,
    "dev_tokens_per_s": 0.0,
    "peak_vram_gb": 0.0,
    "gpu": "NVIDIA L4",
    "batch": 6
  },
  "dev_pred": {"<tweet id>": "OFF"}
}
```

Rules:

- `model` matches the directory name.
- `mode` is `fewshot` or `zeroshot`.
- `scoring` is `v1` (archived first-turn scoring), `v2` (assistant-turn prefix,
  letter variants, fp32 option logits), or `v3` (v2 plus multi-token answer
  search). `shuffled_examples` and `example_order_seed` record the example-order
  condition. `answer_prefix` is the assistant text immediately before the option
  token and `use_system` records whether the Turkish system instruction was
  included (Qwen3 yes, Gemma no). `instruction_language` is `tr` or `en`; `en`
  is Ablation B and appears in the filename as `_en`.
- `threshold` is chosen on the 742 non-example labels for `fewshot`; it is 0
  for `zeroshot`.
- `dev_macro_f1` is computed on all 1,756 dev tweets.
- v2 score CSV columns are `id,label,score,pred,log_option_mass`; v3 adds
  `answer_position` (0-based) and `answer_prefix`; v1 files keep
  `id,label,score,pred`.
- v3 JSON adds `answer_mass_threshold`, `max_answer_tokens`,
  `cal_answer_positions`/`dev_answer_positions`, and a `*_fp32_fallback` timing
  flag when the output head cannot be recomputed in fp32.
- Do not edit `results/summary.json` by hand; run `scripts/collect_results.py`.

After the method freeze, `scripts/run_llm_test.py` writes
`<stem>_test_scores.csv` (`id,score,pred` plus `log_option_mass` for v2, and
`answer_position`/`answer_prefix` for v3) and `<stem>_test_scores.json` under
the same model directory. These contain no test labels.
`scripts/evaluate_test.py` writes `results/test_summary.json` with the test
macro-F1, bootstrap intervals and the pre-specified paired comparisons. For
v3, run `scripts/evaluate_test.py --scoring v3 --out results/test_summary_v3.json`;
the v3 summary is kept separate from the archived v2 summary.

## Contamination check

`results/contamination/<model>.json` contains `model`, `n`, `prompt`,
`max_new_tokens`, `n_exact_ab`, `n_other`, `agreement`, `agreement_rate` and a
`completions` list of `id`, `gold`, `completion` and `exact` for the
first 100 test tweets. The source tweet text is deliberately not stored in the
result file. The prompt never contains the gold label.

## Fine-tuning runs

`results/finetune/<model>/n<size>_run<k>.json` with `model`, `hf_id`, `size`,
`run`, `seed`, `n_dev`, `threshold`, `threshold_method` (`fixed` or `cv`),
`dev_macro_f1`, `dev_off_precision`, `dev_off_recall`, `single_class`, `steps`,
`timing` and `versions`. CV runs add `cv_macro_f1` (macro-F1 of the pooled
out-of-fold predictions used to choose the threshold) and an
`n<size>_run<k>_cv_oof.csv` file (`id,label,score`). Score files:
`n<size>_run<k>_dev_scores.csv` (`id,label,score,pred`) and
`n<size>_run<k>_test_scores.csv` (`id,score,pred`, no labels; scored only after
the freeze). The score is P(OFF). A prediction is OFF only when
`score > threshold`. A tie gives NOT. New CV records include `cv_versions`
for the threshold calculation and retain `versions` for model training.
Archived XLM-R-base JSONs predate the `threshold`/`threshold_method` fields;
they were scored with the fixed 0.5 threshold used by Ablation A.

## Matched scoring measurements

New v3 CSVs contain `initial_score`, the first-position log-odds from the
same forward pass as the prefix search. At position zero the two scores
must coincide. The archived v3 runs predate this column. Use separate
calibration thresholds for the two columns, even within a run. New test
metadata also records actual device, batch, torch version, language,
system prompt flag and order seed. Missing archived GPU fields mean unknown.

`paper_analysis.json` stores ordered calibration sizes and per-model
pairs of mean development macro-F1 and mean within-run sample SD.
The final size uses all 742 rows once, so its placeholder SD is zero.
`later` and `changed` count run–tweet pairs. The two-level intervals
are percentile intervals across 10,000 resamples of runs and tweets.
